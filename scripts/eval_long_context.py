"""Long-context NLL and BPB bucket evaluator for FemtoScienceMoE checkpoints."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

POSITION_BUCKETS: list[tuple[int, int]] = [
    (0, 1024),
    (1024, 2048),
    (2048, 4096),
    (4096, 8192),
    (8192, 12288),
    (12288, 16384),
]


def _bucket_label(lo: int, hi: int) -> str:
    def _k(v: int) -> str:
        return f"{v // 1024}k" if v > 0 and v % 1024 == 0 else str(v)

    return f"{_k(lo)}-{_k(hi)}"


def load_domain_val_chunks(
    data_root: Path,
    domain: str,
    *,
    seq_len: int,
    seqs_per_domain: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load contiguous non-overlapping (x, y) chunks from data_root/<domain>/val.bin."""
    val_path = Path(data_root) / domain / "val.bin"
    if not val_path.exists():
        return []

    mm = np.memmap(val_path, dtype=np.uint16, mode="r")
    n_tot = len(mm)
    if n_tot < 2:
        return []

    chunks: list[tuple[np.ndarray, np.ndarray]] = []
    if n_tot < seq_len + 1:
        arr = np.asarray(mm[:], dtype=np.int64)
        chunks.append((arr[:-1], arr[1:]))
        return chunks

    avail = (n_tot - 1) // seq_len
    n_take = min(max(1, seqs_per_domain), avail)
    for idx in range(n_take):
        start = idx * seq_len
        arr = np.asarray(mm[start : start + seq_len + 1], dtype=np.int64)
        chunks.append((arr[:-1], arr[1:]))
    return chunks


@torch.no_grad()
def _score_chunks_per_token(
    model: FemtoScienceMoE,
    chunks: list[tuple[np.ndarray, np.ndarray]],
    *,
    batch_size: int,
    device: torch.device,
    seq_chunk_size: int = 512,
) -> list[np.ndarray]:
    """Compute per-token cross-entropy NLL using chunked projection along sequence axis."""
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    lm_w = model.lm_head.weight
    vocab_size = model.cfg.vocab_size
    nlls_per_seq: list[np.ndarray] = []

    for b0 in range(0, len(chunks), max(1, batch_size)):
        batch = chunks[b0 : b0 + max(1, batch_size)]
        seq_len_b = len(batch[0][0])
        x_np = np.stack([pair[0] for pair in batch], axis=0)
        y_np = np.stack([pair[1] for pair in batch], axis=0)
        x = torch.from_numpy(x_np).to(device, non_blocking=(device.type == "cuda"))
        y = torch.from_numpy(y_np).to(device, non_blocking=(device.type == "cuda"))

        with amp_ctx:
            h_norm = model.forward_norm_hidden(x)

        batch_nll = torch.empty((len(batch), seq_len_b), dtype=torch.float32)
        for c0 in range(0, seq_len_b, seq_chunk_size):
            c1 = min(seq_len_b, c0 + seq_chunk_size)
            with amp_ctx:
                logits_c = F.linear(h_norm[:, c0:c1, :], lm_w)
            tok_nll = F.cross_entropy(
                logits_c.float().reshape(-1, vocab_size),
                y[:, c0:c1].reshape(-1),
                reduction="none",
            ).view(len(batch), c1 - c0)
            batch_nll[:, c0:c1] = tok_nll.cpu()

        nlls_per_seq.extend(batch_nll.numpy())
    return nlls_per_seq


def _aggregate_stats(
    nll_sum: float, tok_count: int, byte_count: int
) -> dict[str, float | int | None]:
    if tok_count <= 0:
        return {
            "tokens": 0,
            "bytes": 0,
            "bytes_per_token": None,
            "nll": None,
            "ppl": None,
            "bpb": None,
        }
    mean_nll = nll_sum / tok_count
    bpt = byte_count / tok_count
    bpb = (nll_sum / math.log(2.0)) / byte_count if byte_count > 0 else None
    return {
        "tokens": int(tok_count),
        "bytes": int(byte_count),
        "bytes_per_token": bpt,
        "nll": mean_nll,
        "ppl": math.exp(min(20.0, mean_nll)),
        "bpb": bpb,
    }


def evaluate_checkpoint_long_context(
    model: FemtoScienceMoE,
    tokenizer: FemtoScienceTokenizer,
    *,
    domain_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    domain_bucket_bytes: dict[str, dict[str, int]],
    domain_total_bytes: dict[str, int],
    batch_size: int,
    device: torch.device,
    seq_chunk_size: int = 512,
) -> dict[str, Any]:
    """Evaluate one loaded FemtoScienceMoE checkpoint across domains and position buckets."""
    model.eval()
    model.clear_rollout_cache()

    buckets_total: dict[str, list[float]] = {
        _bucket_label(lo, hi): [0.0, 0.0, 0.0] for lo, hi in POSITION_BUCKETS
    }
    overall_nll = 0.0
    overall_tok = 0
    overall_bytes = 0
    domains_out: dict[str, Any] = {}

    for domain, chunks in domain_chunks.items():
        if not chunks:
            continue
        seq_nlls = _score_chunks_per_token(
            model,
            chunks,
            batch_size=batch_size,
            device=device,
            seq_chunk_size=seq_chunk_size,
        )

        dom_nll = 0.0
        dom_tok = 0
        dom_bytes = domain_total_bytes[domain]
        dom_buckets: dict[str, Any] = {}

        for lo, hi in POSITION_BUCKETS:
            lbl = _bucket_label(lo, hi)
            b_nll = 0.0
            b_tok = 0
            for arr in seq_nlls:
                if lo >= len(arr):
                    continue
                hi_eff = min(hi, len(arr))
                b_nll += float(arr[lo:hi_eff].sum())
                b_tok += hi_eff - lo
            b_bytes = domain_bucket_bytes[domain][lbl]
            dom_buckets[lbl] = _aggregate_stats(b_nll, b_tok, b_bytes)
            buckets_total[lbl][0] += b_nll
            buckets_total[lbl][1] += b_tok
            buckets_total[lbl][2] += b_bytes

        for arr in seq_nlls:
            dom_nll += float(arr.sum())
            dom_tok += len(arr)

        overall_nll += dom_nll
        overall_tok += dom_tok
        overall_bytes += dom_bytes
        domains_out[domain] = {
            "n_seqs": len(chunks),
            "overall": _aggregate_stats(dom_nll, dom_tok, dom_bytes),
            "buckets": dom_buckets,
        }

    overall_buckets = {
        lbl: _aggregate_stats(vals[0], int(vals[1]), int(vals[2]))
        for lbl, vals in buckets_total.items()
    }
    return {
        "overall": _aggregate_stats(overall_nll, overall_tok, overall_bytes),
        "buckets": overall_buckets,
        "domains": domains_out,
    }


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:.{digits}f}"


def format_long_context_markdown(report: dict[str, Any]) -> str:
    """Format checkpoint comparison & per-domain bucket BPB tables in Markdown."""
    bucket_labels = [_bucket_label(lo, hi) for lo, hi in POSITION_BUCKETS]
    lines = [
        f"# Long-Context Evaluation (seq_len={report['seq_len']})",
        "",
        "## Checkpoint Summary (BPB across Position Buckets)",
        "| Checkpoint | Step | Train Seq | Overall NLL | Overall BPB | Bytes/Tok | "
        + " | ".join(bucket_labels)
        + " |",
        "|---|---:|---:|---:|---:|---:|" + "|".join("---:" for _ in bucket_labels) + "|",
    ]
    for entry in report["checkpoints"]:
        ov = entry["overall"]
        b_cells = [_fmt_opt(entry["buckets"][lbl]["bpb"]) for lbl in bucket_labels]
        lines.append(
            f"| `{entry['label']}` | {entry['step']:,} | {entry['train_seq_len']:,} | "
            f"{_fmt_opt(ov['nll'])} | {_fmt_opt(ov['bpb'])} | {_fmt_opt(ov['bytes_per_token'], 3)} | "
            + " | ".join(b_cells)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-Domain Breakdown (BPB)",
            "| Checkpoint | Domain | Seqs | Overall NLL | Overall BPB | "
            + " | ".join(bucket_labels)
            + " |",
            "|---|---|---:|---:|---:|" + "|".join("---:" for _ in bucket_labels) + "|",
        ]
    )
    for entry in report["checkpoints"]:
        for dom, dom_res in entry["domains"].items():
            ov = dom_res["overall"]
            b_cells = [_fmt_opt(dom_res["buckets"][lbl]["bpb"]) for lbl in bucket_labels]
            lines.append(
                f"| `{entry['label']}` | `{dom}` | {dom_res['n_seqs']} | "
                f"{_fmt_opt(ov['nll'])} | {_fmt_opt(ov['bpb'])} | "
                + " | ".join(b_cells)
                + " |"
            )
    return "\n".join(lines)


def _precompute_domain_bytes(
    tokenizer: FemtoScienceTokenizer,
    domain_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    bucket_bytes: dict[str, dict[str, int]] = {}
    total_bytes: dict[str, int] = {}
    for domain, chunks in domain_chunks.items():
        dom_b_map = {_bucket_label(lo, hi): 0 for lo, hi in POSITION_BUCKETS}
        dom_tot = 0
        for _x, y in chunks:
            y_list = y.tolist()
            dom_tot += len(tokenizer.decode(y_list, skip_special_tokens=False).encode("utf-8"))
            for lo, hi in POSITION_BUCKETS:
                if lo >= len(y_list):
                    continue
                hi_eff = min(hi, len(y_list))
                lbl = _bucket_label(lo, hi)
                dom_b_map[lbl] += len(
                    tokenizer.decode(y_list[lo:hi_eff], skip_special_tokens=False).encode("utf-8")
                )
        bucket_bytes[domain] = dom_b_map
        total_bytes[domain] = dom_tot
    return bucket_bytes, total_bytes


def run_long_context_eval(
    *,
    ckpt_paths: list[Path],
    tokenizer_path: Path,
    data_root: Path,
    domains: list[str],
    seq_len: int = 16384,
    seqs_per_domain: int = 8,
    batch_size: int = 1,
    device: str = "cpu",
    seq_chunk_size: int = 512,
) -> dict[str, Any]:
    tok = FemtoScienceTokenizer.load(tokenizer_path)
    dev = torch.device(device)

    domain_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for dom in domains:
        chunks = load_domain_val_chunks(
            data_root, dom, seq_len=seq_len, seqs_per_domain=seqs_per_domain
        )
        if chunks:
            domain_chunks[dom] = chunks
        else:
            print(f"[WARN] Skipping domain {dom!r}: missing or empty val.bin under {data_root}", flush=True)

    if not domain_chunks:
        raise FileNotFoundError(f"No valid val.bin chunks found under {data_root} for {domains}")

    domain_bucket_bytes, domain_total_bytes = _precompute_domain_bytes(tok, domain_chunks)

    checkpoints_out: list[dict[str, Any]] = []
    model: FemtoScienceMoE | None = None
    prev_cfg: ModelConfig | None = None

    for ckpt_path in ckpt_paths:
        if not ckpt_path.exists():
            print(f"[WARN] Skipping missing checkpoint: {ckpt_path}", flush=True)
            continue
        t0 = time.perf_counter()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(ckpt.get("step", 0))
        cfg = ModelConfig(**ckpt["model_cfg"])
        if model is None or cfg != prev_cfg:
            if model is not None:
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            model = FemtoScienceMoE(cfg).to(dev)
            prev_cfg = cfg
        model.load_state_dict(ckpt["model"], strict=True)
        del ckpt

        res = evaluate_checkpoint_long_context(
            model,
            tok,
            domain_chunks=domain_chunks,
            domain_bucket_bytes=domain_bucket_bytes,
            domain_total_bytes=domain_total_bytes,
            batch_size=batch_size,
            device=dev,
            seq_chunk_size=seq_chunk_size,
        )
        label = f"{ckpt_path.parent.name}/{ckpt_path.name}@{step}"
        checkpoints_out.append(
            {
                "label": label,
                "ckpt": str(ckpt_path),
                "step": step,
                "train_seq_len": int(cfg.seq_len),
                "wall_s": round(time.perf_counter() - t0, 2),
                **res,
            }
        )

    if not checkpoints_out:
        raise FileNotFoundError(f"No readable checkpoints found in {ckpt_paths}")

    return {
        "seq_len": seq_len,
        "seqs_per_domain": seqs_per_domain,
        "domains": list(domain_chunks.keys()),
        "position_buckets": [_bucket_label(lo, hi) for lo, hi in POSITION_BUCKETS],
        "checkpoints": checkpoints_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate FemtoScienceMoE checkpoints across long-context position buckets"
    )
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", default=["papers", "code", "stem_edu", "dna"])
    parser.add_argument(
        "--seq-len",
        "--max-seq-len",
        dest="seq_len",
        type=int,
        default=16384,
    )
    parser.add_argument("--seqs-per-domain", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-chunk-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    ckpts = [Path(os.path.expandvars(str(p))) for p in args.ckpts]
    tokenizer = Path(os.path.expandvars(str(args.tokenizer)))
    data_root = Path(os.path.expandvars(str(args.data_root)))
    out_json = Path(os.path.expandvars(str(args.out_json))) if args.out_json else None

    report = run_long_context_eval(
        ckpt_paths=ckpts,
        tokenizer_path=tokenizer,
        data_root=data_root,
        domains=list(args.domains),
        seq_len=args.seq_len,
        seqs_per_domain=args.seqs_per_domain,
        batch_size=args.batch_size,
        device=args.device,
        seq_chunk_size=args.seq_chunk_size,
    )
    print(format_long_context_markdown(report), flush=True)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
