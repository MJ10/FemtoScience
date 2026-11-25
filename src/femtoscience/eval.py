"""Per-modality validation loss / bits-per-byte evaluator and qualitative probes."""

from __future__ import annotations

import argparse
import math
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from femtoscience.data.loader import DomainShardSplit, iter_val_batches
from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

DEFAULT_PROBES: list[tuple[str, str]] = [
    ("SMILES", "[START_SMILES]CC(=O)Oc1ccccc1"),
    ("Protein", "Organism: Escherichia coli\n[START_AMINO]MKTVRQERLKSIV"),
    ("Math", "Question: Differentiate f(x) = x^3 + 2x.\n<|im_start|>assistant\n<|think|>"),
    ("Agentic", "<|im_start|>user\nCompute MW of ethanol.<|im_end|>\n<|im_start|>assistant\n<|tool_call|>"),
]


@torch.no_grad()
def evaluate_domains(
    model: FemtoScienceMoE,
    *,
    data_root: Path,
    weights: dict[str, float],
    batch_size: int,
    seq_len: int,
    max_batches: int = 16,
    device: str | torch.device = "cpu",
    tokenizer: FemtoScienceTokenizer | None = None,
    doc_mask: bool = False,
    ce_chunk_size: int = 1024,
) -> dict[str, dict[str, float]]:
    """Evaluate CE loss, PPL, and optional exact BPB per domain and overall weighted average."""
    was_training = model.training
    model.eval()

    results: dict[str, dict[str, float]] = {}
    weighted_loss = 0.0
    weighted_bpb = 0.0
    total_w = 0.0
    total_w_bpb = 0.0

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for domain, w in weights.items():
        dom_dir = Path(data_root) / domain
        if not (dom_dir / "manifest.json").exists():
            continue
        split = DomainShardSplit(dom_dir, split="val")
        if split.total_tokens == 0:
            continue

        batches = iter_val_batches(
            split,
            batch_size=batch_size,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
            return_doc_ids=doc_mask,
        )
        nll_sum = 0.0
        tok_count = 0
        byte_count = 0
        chunk = max(1, ce_chunk_size)

        for batch in batches:
            if doc_mask:
                x, y, pos_ids, doc_ids = batch
            else:
                x, y, pos_ids = batch
                doc_ids = None
            with amp_ctx:
                h_norm = model.forward_norm_hidden(x, position_ids=pos_ids, doc_ids=doc_ids)
            h_flat = h_norm.reshape(-1, h_norm.shape[-1])
            y_flat = y.reshape(-1)
            batch_nll = 0.0
            for start in range(0, h_flat.shape[0], chunk):
                end = min(start + chunk, h_flat.shape[0])
                with amp_ctx:
                    logits_c = F.linear(h_flat[start:end], model.lm_head.weight)
                batch_nll += float(
                    F.cross_entropy(logits_c.float(), y_flat[start:end], reduction="sum").item()
                )
            del h_norm, h_flat
            nll_sum += batch_nll
            tok_count += int(y.numel())
            if tokenizer is not None:
                for row in y.tolist():
                    byte_count += len(tokenizer.decode(row, skip_special_tokens=False).encode("utf-8"))

        if tok_count == 0:
            continue
        mean_loss = nll_sum / tok_count
        ppl = math.exp(min(20.0, mean_loss))
        entry: dict[str, float] = {"loss": mean_loss, "ppl": ppl, "tokens": float(tok_count)}
        if tokenizer is not None and byte_count > 0:
            entry["bpb"] = (nll_sum / math.log(2.0)) / byte_count
        results[domain] = entry

        if w > 0:
            weighted_loss += float(w) * mean_loss
            total_w += float(w)
            if "bpb" in entry:
                weighted_bpb += float(w) * entry["bpb"]
                total_w_bpb += float(w)

    if total_w > 0:
        avg = weighted_loss / total_w
        overall: dict[str, float] = {"loss": avg, "ppl": math.exp(min(20.0, avg))}
        if total_w_bpb > 0:
            overall["bpb"] = weighted_bpb / total_w_bpb
        results["overall"] = overall

    if was_training:
        model.train()
    return results


def format_eval_table(results: dict[str, dict[str, float]]) -> str:
    has_bpb = any("bpb" in v for k, v in results.items() if k != "overall")
    header = "| Domain | Val Loss | PPL |" + (" BPB |" if has_bpb else "")
    sep = "|---|---:|---:|" + ("---:|" if has_bpb else "")
    lines = [header, sep]
    for dom, metrics in results.items():
        row = f"| {dom} | {metrics['loss']:.4f} | {metrics['ppl']:.2f} |"
        if has_bpb:
            row += f" {metrics.get('bpb', float('nan')):.4f} |" if "bpb" in metrics else " - |"
        lines.append(row)
    return "\n".join(lines)


def run_probes(
    model: FemtoScienceMoE, tokenizer: FemtoScienceTokenizer, device: str | torch.device, max_new_tokens: int = 32
) -> list[tuple[str, str]]:
    outputs: list[tuple[str, str]] = []
    for label, prompt in DEFAULT_PROBES:
        ids = tokenizer.encode(prompt, add_bos=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=tokenizer.eos_id)
        outputs.append((label, tokenizer.decode(gen[0].tolist(), skip_special_tokens=False)))
    return outputs


def load_model_from_checkpoint(ckpt_path: Path, device: str | torch.device) -> tuple[FemtoScienceMoE, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = FemtoScienceMoE(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a FemtoScience checkpoint across modalities")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_mix.toml"))
    parser.add_argument("--stage", type=str, default="ablation_2b")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--doc-mask", action="store_true", help="Isolate packed documents across EOS boundaries")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, ckpt = load_model_from_checkpoint(args.ckpt, args.device)
    data_cfg = tomllib.loads(args.data_config.read_text())
    weights = data_cfg["stages"][args.stage]["weights"]
    tok = FemtoScienceTokenizer.load(args.tokenizer) if args.tokenizer else None

    results = evaluate_domains(
        model,
        data_root=args.data_root,
        weights=weights,
        batch_size=args.batch_size,
        seq_len=model.cfg.seq_len,
        max_batches=args.max_batches,
        device=args.device,
        tokenizer=tok,
        doc_mask=args.doc_mask,
    )
    print(f"Checkpoint: {args.ckpt} (step={ckpt.get('step', '?')})")
    print(format_eval_table(results))

    if args.probes and tok is not None:
        print("\n=== Qualitative Probes ===")
        for label, text in run_probes(model, tok, args.device):
            print(f"[{label}]\n{text}\n")


if __name__ == "__main__":
    main()
