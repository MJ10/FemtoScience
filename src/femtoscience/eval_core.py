"""Offline MosaicML/DCLM CORE 22-task evaluator over a local eval_bundle directory."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from femtoscience.data.loader import compute_position_ids
from femtoscience.eval import load_model_from_checkpoint
from femtoscience.model import FemtoScienceMoE
from femtoscience.tokenizer import FemtoScienceTokenizer


def load_random_baselines(meta_csv: Path) -> dict[str, float]:
    """Load random baseline accuracy fractions keyed by task label."""
    baselines: dict[str, float] = {}
    with meta_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get("Eval Task") or "").strip()
            raw_val = (row.get("Random baseline") or "").strip()
            if label and raw_val:
                baselines[label] = float(raw_val) * 0.01
    return baselines


def load_reference_csv(ref_csv: Path | None) -> tuple[dict[str, tuple[float, float]], float | None]:
    """Load optional reference model CSV (e.g., openai-community-gpt2-xl.csv)."""
    if ref_csv is None or not ref_csv.exists():
        return {}, None
    per_task: dict[str, tuple[float, float]] = {}
    core_score: float | None = None
    with ref_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            cleaned = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
            task = cleaned.get("Task", "")
            if not task:
                continue
            if task == "CORE" and cleaned.get("Centered"):
                core_score = float(cleaned["Centered"])
            elif cleaned.get("Accuracy") and cleaned.get("Centered"):
                per_task[task] = (float(cleaned["Accuracy"]), float(cleaned["Centered"]))
    return per_task, core_score


def _sample_fewshot(
    items: list[dict[str, Any]],
    idx: int,
    num_fewshot: int,
    *,
    has_categories: bool,
) -> list[dict[str, Any]]:
    if num_fewshot <= 0 or len(items) <= 1:
        return []
    rng = random.Random(1234 + idx)
    target_cat = items[idx].get("category") if has_categories else None
    same_cat = [
        i for i in range(len(items)) if i != idx and (target_cat is None or items[i].get("category") == target_cat)
    ]
    pool = same_cat if len(same_cat) >= num_fewshot else [i for i in range(len(items)) if i != idx]
    chosen = rng.sample(pool, min(num_fewshot, len(pool)))
    return [items[i] for i in chosen]


def _format_example(item: dict[str, Any], task_type: str, delim: str, *, include_answer: bool) -> str:
    if task_type == "multiple_choice":
        ctx = str(item["query"]).rstrip()
        if not include_answer:
            return ctx
        return f"{ctx}{delim}{item['choices'][int(item['gold'])]}"
    if task_type == "schema":
        gold = int(item["gold"])
        ctx = str(item["context_options"][gold]).rstrip()
        if not include_answer:
            return ctx
        return f"{ctx}{delim}{str(item['continuation']).strip()}"
    if task_type == "language_modeling":
        ctx = str(item["context"]).rstrip()
        if not include_answer:
            return ctx
        return f"{ctx}{delim}{str(item['continuation']).strip()}"
    raise ValueError(f"Unsupported icl_task_type: {task_type}")


def _finalize_span(
    ctx_raw_ids: list[int],
    full_raw_ids: list[int],
    *,
    max_seq_len: int,
    prefix_ids: list[int],
) -> tuple[list[int], int, int]:
    """Combine prefix + context/full token IDs and isolate continuation [start, end)."""
    ctx_ids = prefix_ids + ctx_raw_ids
    full_ids = prefix_ids + full_raw_ids

    lcp = 0
    lim = min(len(ctx_ids), max(0, len(full_ids) - 1))
    while lcp < lim and ctx_ids[lcp] == full_ids[lcp]:
        lcp += 1

    if len(full_ids) > max_seq_len:
        drop = len(full_ids) - max_seq_len
        full_ids = full_ids[drop:]
        lcp = max(1, lcp - drop)

    start = max(1, min(lcp, len(full_ids) - 1))
    return full_ids, start, len(full_ids)


def _encode_prompt_span(
    tokenizer: FemtoScienceTokenizer,
    *,
    prefix_text: str,
    context_text: str,
    continuation: str,
    delim: str,
    max_seq_len: int,
    prefix_ids: list[int],
) -> tuple[list[int], int, int]:
    """Encode context+continuation cleanly and return (token_ids, cont_start, cont_end)."""
    ctx_base = f"{prefix_text}{context_text}{delim.rstrip(' ')}"
    full_text = f"{prefix_text}{context_text}{delim}{continuation}"
    return _finalize_span(
        tokenizer.encode(ctx_base, add_bos=False),
        tokenizer.encode(full_text, add_bos=False),
        max_seq_len=max_seq_len,
        prefix_ids=prefix_ids,
    )


def _prepare_task_records(
    task: dict[str, Any],
    items: list[dict[str, Any]],
    tokenizer: FemtoScienceTokenizer,
    *,
    max_seq_len: int,
    prefix_ids: list[int],
    max_examples: int,
) -> tuple[list[tuple[int, int, list[int], int, int]], list[int]]:
    task_type = str(task["icl_task_type"])
    shots_cfg = task.get("num_fewshot", [0])
    num_fewshot = int(shots_cfg[0] if isinstance(shots_cfg, list) else shots_cfg)
    delim = str(task.get("continuation_delimiter", " "))
    delim_no_trail = delim.rstrip(" ")
    has_categories = bool(task.get("has_categories", False))

    limit = len(items) if max_examples <= 0 else min(len(items), max_examples)
    specs: list[tuple[int, int, int]] = []
    unique_ctx_texts: list[str] = []
    ctx_to_idx: dict[str, int] = {}
    full_texts: list[str] = []
    golds: list[int] = []

    def _add_spec(item_idx: int, opt_idx: int, ctx_base: str, full_text: str) -> None:
        c_idx = ctx_to_idx.get(ctx_base)
        if c_idx is None:
            c_idx = len(unique_ctx_texts)
            ctx_to_idx[ctx_base] = c_idx
            unique_ctx_texts.append(ctx_base)
        specs.append((item_idx, opt_idx, c_idx))
        full_texts.append(full_text)

    for idx in range(limit):
        item = items[idx]
        fewshot = _sample_fewshot(items, idx, num_fewshot, has_categories=has_categories)
        few_strs = [_format_example(ex, task_type, delim, include_answer=True) for ex in fewshot]
        few_prefix = ("\n\n".join(few_strs) + "\n\n") if few_strs else ""

        if task_type == "multiple_choice":
            golds.append(int(item["gold"]))
            ctx_text = str(item["query"]).rstrip()
            ctx_base = f"{few_prefix}{ctx_text}{delim_no_trail}"
            for opt_idx, choice in enumerate(item["choices"]):
                _add_spec(idx, opt_idx, ctx_base, f"{few_prefix}{ctx_text}{delim}{choice}")
        elif task_type == "schema":
            golds.append(int(item["gold"]))
            cont = str(item["continuation"]).strip()
            for opt_idx, ctx_opt in enumerate(item["context_options"]):
                ctx_text = str(ctx_opt).rstrip()
                _add_spec(
                    idx,
                    opt_idx,
                    f"{few_prefix}{ctx_text}{delim_no_trail}",
                    f"{few_prefix}{ctx_text}{delim}{cont}",
                )
        elif task_type == "language_modeling":
            golds.append(0)
            ctx_text = str(item["context"]).rstrip()
            cont = str(item["continuation"]).strip()
            _add_spec(
                idx,
                0,
                f"{few_prefix}{ctx_text}{delim_no_trail}",
                f"{few_prefix}{ctx_text}{delim}{cont}",
            )
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

    ctx_encoded = tokenizer.encode_batch(unique_ctx_texts, add_bos=False)
    full_encoded = tokenizer.encode_batch(full_texts, add_bos=False)

    records: list[tuple[int, int, list[int], int, int]] = []
    for (item_idx, opt_idx, c_idx), full_raw in zip(specs, full_encoded):
        ids, s, e = _finalize_span(
            ctx_encoded[c_idx],
            full_raw,
            max_seq_len=max_seq_len,
            prefix_ids=prefix_ids,
        )
        records.append((item_idx, opt_idx, ids, s, e))

    return records, golds


@torch.no_grad()
def evaluate_core_bundle(
    model: FemtoScienceMoE,
    tokenizer: FemtoScienceTokenizer,
    bundle_dir: Path,
    *,
    prefix_mode: str = "none",
    batch_size: int = 32,
    max_examples: int = 0,
    task_filter: set[str] | None = None,
    device: str | torch.device = "cpu",
    compile_model: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate FemtoScienceMoE across the CORE ICL suite and compute centered composite score."""
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    core_cfg = yaml.safe_load((bundle_dir / "core.yaml").read_text())
    baselines = load_random_baselines(bundle_dir / "eval_meta_data.csv")
    prefix_ids = [tokenizer.eos_id] if prefix_mode == "eos" else []
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )
    hidden_fn = (
        torch.compile(model.forward_norm_hidden, dynamic=True)
        if (compile_model and dev.type == "cuda")
        else model.forward_norm_hidden
    )

    active_tasks = [
        t for t in core_cfg["icl_tasks"] if not task_filter or str(t["label"]) in task_filter
    ]
    total_tasks = len(active_tasks)
    task_results: dict[str, dict[str, float]] = {}
    centered_scores: list[float] = []

    for ti, task in enumerate(active_tasks, start=1):
        t0 = time.perf_counter()
        label = str(task["label"])
        task_type = str(task["icl_task_type"])
        data_path = bundle_dir / "eval_data" / str(task["dataset_uri"])
        items = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
        records, golds = _prepare_task_records(
            task,
            items,
            tokenizer,
            max_seq_len=model.cfg.seq_len,
            prefix_ids=prefix_ids,
            max_examples=max_examples,
        )

        # Sort longest->shortest so padded batch width stays tight without wasted compute.
        records.sort(key=lambda r: len(r[2]), reverse=True)
        n_items = len(golds)
        mc_losses: dict[int, dict[int, float]] = {}
        lm_correct = [False] * n_items

        for b0 in range(0, len(records), batch_size):
            batch = records[b0 : b0 + batch_size]
            width = max(len(r[2]) for r in batch)
            x_cpu = torch.zeros((len(batch), width), dtype=torch.long)
            flat_b: list[int] = []
            flat_t: list[int] = []
            flat_tgt: list[int] = []
            spans: list[tuple[int, int, int, int]] = []
            for bi, (item_idx, opt_idx, ids, s, e) in enumerate(batch):
                x_cpu[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                off = len(flat_b)
                span_len = max(0, e - s)
                for t in range(s, e):
                    flat_b.append(bi)
                    flat_t.append(t - 1)
                    flat_tgt.append(ids[t])
                spans.append((item_idx, opt_idx, off, span_len))

            if not flat_b:
                continue
            x = x_cpu.to(dev, non_blocking=True)
            pos = compute_position_ids(x, tokenizer.eos_id)
            b_t = torch.tensor(flat_b, dtype=torch.long, device=dev)
            t_t = torch.tensor(flat_t, dtype=torch.long, device=dev)
            tgt_t = torch.tensor(flat_tgt, dtype=torch.long, device=dev)

            with amp_ctx:
                h_norm = hidden_fn(x, pos)
                flat_h = h_norm[b_t, t_t]
                flat_logits = model.lm_head(flat_h).float()

            if task_type == "language_modeling":
                matches = (flat_logits.argmax(dim=-1) == tgt_t).tolist()
                for item_idx, _, off, span_len in spans:
                    if span_len > 0:
                        lm_correct[item_idx] = all(matches[off : off + span_len])
            else:
                nlls = F.cross_entropy(flat_logits, tgt_t, reduction="none").tolist()
                for item_idx, opt_idx, off, span_len in spans:
                    if span_len > 0:
                        mc_losses.setdefault(item_idx, {})[opt_idx] = (
                            sum(nlls[off : off + span_len]) / span_len
                        )

        if task_type == "language_modeling":
            correct = sum(1 for ok in lm_correct if ok)
        else:
            correct = sum(
                1
                for idx in range(n_items)
                if min(mc_losses[idx].items(), key=lambda kv: kv[1])[0] == golds[idx]
            )

        acc = correct / max(1, n_items)
        rand_base = baselines.get(label, 0.0)
        centered = (acc - rand_base) / max(1e-9, 1.0 - rand_base)
        centered_scores.append(centered)
        task_results[label] = {
            "accuracy": acc,
            "centered": centered,
            "random_baseline": rand_base,
            "n_examples": float(n_items),
        }
        if verbose:
            dt = time.perf_counter() - t0
            print(
                f"[CORE] {ti}/{total_tasks} {label}: acc={acc:.4f} centered={centered:.4f} "
                f"n={n_items} ({dt:.1f}s)",
                flush=True,
            )

    core_score = sum(centered_scores) / max(1, len(centered_scores))
    if was_training:
        model.train()
    return {"core_score": core_score, "tasks": task_results}


def format_core_table(
    results: dict[str, Any],
    *,
    ref_csv: Path | None = None,
    ref_name: str = "GPT-2 XL",
) -> str:
    ref_tasks, ref_core = load_reference_csv(ref_csv)
    has_ref = bool(ref_tasks)
    header = "| Task | N | Acc | Centered |" + (f" {ref_name} Centered |" if has_ref else "")
    sep = "|---|---:|---:|---:|" + ("---:|" if has_ref else "")
    lines = [header, sep]
    for label, metrics in results["tasks"].items():
        row = (
            f"| {label} | {int(metrics['n_examples'])} | "
            f"{metrics['accuracy']:.4f} | {metrics['centered']:.4f} |"
        )
        if has_ref:
            ref_c = ref_tasks[label][1] if label in ref_tasks else float("nan")
            row += f" {ref_c:.4f} |"
        lines.append(row)
    summary = f"| **CORE** | {len(results['tasks'])} tasks | — | **{results['core_score']:.4f}** |"
    if has_ref:
        summary += f" {ref_core:.4f} |" if ref_core is not None else " — |"
    lines.append(summary)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FemtoScienceMoE on the 22-task CORE eval_bundle (DCLM / nanochat format)")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(os.environ.get("FEMTOSCIENCE_EVAL_BUNDLE", "eval_bundle")),
        help="CORE eval_bundle directory (default: $FEMTOSCIENCE_EVAL_BUNDLE or ./eval_bundle)",
    )
    parser.add_argument("--prefix-mode", choices=["none", "eos"], default="none")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--ref-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, ckpt = load_model_from_checkpoint(args.ckpt, args.device)
    tok = FemtoScienceTokenizer.load(args.tokenizer)
    ref_csv = args.ref_csv or (args.bundle_dir / "openai-community-gpt2-xl.csv")
    task_filter = set(args.tasks) if args.tasks else None

    res = evaluate_core_bundle(
        model,
        tok,
        args.bundle_dir,
        prefix_mode=args.prefix_mode,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
        task_filter=task_filter,
        device=args.device,
        compile_model=args.compile,
        verbose=not args.quiet,
    )
    print(f"Checkpoint: {args.ckpt} (step={ckpt.get('step', '?')}, prefix={args.prefix_mode})")
    print(format_core_table(res, ref_csv=ref_csv))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"step": ckpt.get("step"), "prefix": args.prefix_mode, **res}, indent=2))


if __name__ == "__main__":
    main()
