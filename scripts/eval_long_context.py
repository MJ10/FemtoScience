"""Long-context NLL / bits-per-byte by position bucket for FemtoScienceMoE checkpoints.

Each domain contributes ``--seqs-per-domain`` contiguous, non-overlapping ``--seq-len`` windows from
the start of ``<data-root>/<domain>/val.bin``. A window is a packed stream of documents separated
by EOS, so it can be scored in two ways (``--modes``):

``window``  positions run 0..seq_len-1 across the whole window and attention is plain causal, so a
            token late in the window attends to every earlier (unrelated) document. This is the
            mode behind the README long-context table. Buckets are by offset in the window.
``doc``     training-time packing semantics (``eval.py --doc-mask``): RoPE positions restart after
            every EOS and attention is restricted to the current document (FlexAttention block mask
            on CUDA). Reported twice: by window offset (``buckets``, comparable to ``window``) and
            by position inside the document (``doc_buckets``), which is what actually measures use
            of long context. Short-document domains (e.g. DNA, ~4K-token chunks) simply have no
            tokens in the high ``doc_buckets``; the table reports token counts so empty or thin
            buckets are visible.

Bytes are counted exactly per token (byte-level BPE pieces, atomic modality tokens as their
literal), so bucket BPB = sum(NLL) / ln 2 / sum(bytes) over the tokens in that bucket.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from femtoscience.data.loader import compute_position_and_doc_ids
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
MODES = ("window", "doc")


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


def _domain_eos_id(data_root: Path, domain: str, default: int) -> int:
    manifest = Path(data_root) / domain / "manifest.json"
    if manifest.exists():
        return int(json.loads(manifest.read_text()).get("eos_id", default))
    return default


def token_byte_lengths(tokenizer: FemtoScienceTokenizer) -> np.ndarray:
    """Exact UTF-8 byte length that each token id contributes to ``tokenizer.decode``."""
    raw = tokenizer._tok
    n = raw.get_vocab_size()
    out = np.zeros(n, dtype=np.int64)
    added = {tid: tok.content for tid, tok in raw.get_added_tokens_decoder().items()}
    for tid in range(n):
        literal = tokenizer._atomic_id_to_literal.get(tid)
        if literal is not None:
            out[tid] = len(literal.encode("utf-8"))
        elif tid in added:
            out[tid] = len(added[tid].encode("utf-8"))
        else:
            piece = raw.id_to_token(tid)
            out[tid] = len(piece) if piece is not None else 0  # byte-level BPE: one char per byte
    return out


def doc_positions(x: np.ndarray, eos_id: int) -> np.ndarray:
    """Position of each input token inside its document (resets right after EOS), as in training."""
    pos, _ = compute_position_and_doc_ids(torch.from_numpy(x[None, :]), eos_id)
    return pos[0].numpy()


@torch.no_grad()
def _score_chunks_per_token(
    model: FemtoScienceMoE,
    chunks: list[tuple[np.ndarray, np.ndarray]],
    *,
    batch_size: int,
    device: torch.device,
    seq_chunk_size: int = 512,
    mode: str = "window",
    eos_id: int | None = None,
) -> list[np.ndarray]:
    """Per-token cross-entropy NLL using chunked projection along the sequence axis."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    if mode == "doc" and eos_id is None:
        raise ValueError("mode='doc' needs eos_id")
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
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
            if mode == "doc":
                pos_ids, doc_ids = compute_position_and_doc_ids(x, int(eos_id))
                h_norm = model.forward_norm_hidden(x, position_ids=pos_ids, doc_ids=doc_ids)
            else:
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


def _aggregate_stats(nll_sum: float, tok_count: int, byte_count: int) -> dict[str, float | int | None]:
    if tok_count <= 0:
        return {"tokens": 0, "bytes": 0, "bytes_per_token": None, "nll": None, "ppl": None, "bpb": None}
    mean_nll = nll_sum / tok_count
    return {
        "tokens": int(tok_count),
        "bytes": int(byte_count),
        "bytes_per_token": byte_count / tok_count,
        "nll": mean_nll,
        "ppl": math.exp(min(20.0, mean_nll)),
        "bpb": (nll_sum / math.log(2.0)) / byte_count if byte_count > 0 else None,
    }


def _bucketize(nlls: list[np.ndarray], keys: list[np.ndarray], byte_lens: list[np.ndarray]) -> dict[str, list[float]]:
    """Sum (nll, tokens, bytes) per position bucket, bucketing token i by ``keys[i]``."""
    out: dict[str, list[float]] = {}
    for lo, hi in POSITION_BUCKETS:
        acc = [0.0, 0.0, 0.0]
        for nll, key, nb in zip(nlls, keys, byte_lens):
            sel = (key >= lo) & (key < hi)
            acc[0] += float(nll[sel].sum())
            acc[1] += float(sel.sum())
            acc[2] += float(nb[sel].sum())
        out[_bucket_label(lo, hi)] = acc
    return out


def evaluate_checkpoint_long_context(
    model: FemtoScienceMoE,
    *,
    domain_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    domain_eos: dict[str, int],
    byte_table: np.ndarray,
    batch_size: int,
    device: torch.device,
    mode: str = "window",
    seq_chunk_size: int = 512,
) -> dict[str, Any]:
    """Evaluate one loaded checkpoint in one attention mode across domains and position buckets."""
    model.eval()
    model.clear_rollout_cache()

    labels = [_bucket_label(lo, hi) for lo, hi in POSITION_BUCKETS]
    tot_win = {lbl: [0.0, 0.0, 0.0] for lbl in labels}
    tot_doc = {lbl: [0.0, 0.0, 0.0] for lbl in labels}
    overall = [0.0, 0, 0]
    domains_out: dict[str, Any] = {}

    for domain, chunks in domain_chunks.items():
        if not chunks:
            continue
        eos = domain_eos[domain]
        nlls = _score_chunks_per_token(
            model, chunks, batch_size=batch_size, device=device, seq_chunk_size=seq_chunk_size, mode=mode, eos_id=eos
        )
        byte_lens = [byte_table[y] for _x, y in chunks]
        win_keys = [np.arange(len(x)) for x, _y in chunks]
        win = _bucketize(nlls, win_keys, byte_lens)
        dom_nll = float(sum(a.sum() for a in nlls))
        dom_tok = int(sum(len(a) for a in nlls))
        dom_bytes = int(sum(b.sum() for b in byte_lens))
        entry: dict[str, Any] = {
            "n_seqs": len(chunks),
            "overall": _aggregate_stats(dom_nll, dom_tok, dom_bytes),
            "buckets": {lbl: _aggregate_stats(v[0], int(v[1]), int(v[2])) for lbl, v in win.items()},
        }
        for lbl, v in win.items():
            for k in range(3):
                tot_win[lbl][k] += v[k]
        if mode == "doc":
            doc_keys = [doc_positions(x, eos) for x, _y in chunks]
            doc = _bucketize(nlls, doc_keys, byte_lens)
            entry["doc_buckets"] = {lbl: _aggregate_stats(v[0], int(v[1]), int(v[2])) for lbl, v in doc.items()}
            for lbl, v in doc.items():
                for k in range(3):
                    tot_doc[lbl][k] += v[k]
        overall[0] += dom_nll
        overall[1] += dom_tok
        overall[2] += dom_bytes
        domains_out[domain] = entry

    out: dict[str, Any] = {
        "overall": _aggregate_stats(overall[0], int(overall[1]), int(overall[2])),
        "buckets": {lbl: _aggregate_stats(v[0], int(v[1]), int(v[2])) for lbl, v in tot_win.items()},
        "domains": domains_out,
    }
    if mode == "doc":
        out["doc_buckets"] = {lbl: _aggregate_stats(v[0], int(v[1]), int(v[2])) for lbl, v in tot_doc.items()}
    return out


def domain_doc_stats(chunks: list[tuple[np.ndarray, np.ndarray]], eos_id: int) -> dict[str, Any]:
    """Document-length statistics of the scored windows (segments between EOS tokens)."""
    lens: list[int] = []
    n_eos = 0
    for x, _y in chunks:
        cuts = np.flatnonzero(x == eos_id)
        n_eos += len(cuts)
        bounds = np.concatenate([[-1], cuts, [len(x) - 1]])
        lens.extend(int(b - a) for a, b in itertools.pairwise(bounds) if b > a)
    if not lens:
        return {"segments": 0}
    arr = np.asarray(lens)
    return {
        "eos_per_window": n_eos / max(1, len(chunks)),
        "segments": len(lens),
        "median_segment_tokens": float(np.median(arr)),
        "max_segment_tokens": int(arr.max()),
    }


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:.{digits}f}"


def format_long_context_markdown(report: dict[str, Any]) -> str:
    """Per-mode checkpoint summaries and per-domain bucket BPB tables in Markdown."""
    labels = [_bucket_label(lo, hi) for lo, hi in POSITION_BUCKETS]
    lines = [f"# Long-context evaluation (seq_len={report['seq_len']}, {report['seqs_per_domain']} windows/domain)"]
    stats = report.get("domain_doc_stats", {})
    if stats:
        lines += [
            "",
            "| Domain | EOS / window | Segments | Median segment tokens | Max segment tokens |",
            "|---|---:|---:|---:|---:|",
        ]
        for dom, s in stats.items():
            lines.append(
                f"| `{dom}` | {_fmt_opt(s.get('eos_per_window'), 1)} | {s.get('segments', 0)} | "
                f"{_fmt_opt(s.get('median_segment_tokens'), 0)} | {s.get('max_segment_tokens', '—')} |"
            )

    def _table(title: str, key: str, mode: str, with_tokens: bool) -> None:
        lines.extend(["", f"## {title}", "| Checkpoint | Domain | Overall BPB | " + " | ".join(labels) + " |"])
        lines.append("|---|---|---:|" + "---:|" * len(labels))
        for entry in report["checkpoints"]:
            res = entry["modes"].get(mode)
            if res is None:
                continue
            rows = [("all", res)] + list(res["domains"].items())
            for dom, r in rows:
                if key not in r:
                    continue
                cells = []
                for lbl in labels:
                    b = r[key][lbl]
                    cell = _fmt_opt(b["bpb"])
                    if with_tokens and b["tokens"]:
                        cell += f" ({b['tokens']:,})"
                    cells.append(cell)
                lines.append(
                    f"| `{entry['label']}` | `{dom}` | {_fmt_opt(r['overall']['bpb'])} | " + " | ".join(cells) + " |"
                )

    modes = report.get("modes", [])
    if "window" in modes:
        _table("window: no doc mask, positions 0..L-1 (BPB by window offset)", "buckets", "window", False)
    if "doc" in modes:
        _table("doc: EOS position reset + doc mask (BPB by window offset)", "buckets", "doc", False)
        _table(
            "doc: EOS position reset + doc mask (BPB by position inside the document, tokens)",
            "doc_buckets",
            "doc",
            True,
        )
    return "\n".join(lines)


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
    modes: tuple[str, ...] | list[str] = ("window",),
) -> dict[str, Any]:
    tok = FemtoScienceTokenizer.load(tokenizer_path)
    dev = torch.device(device)
    byte_table = token_byte_lengths(tok)

    domain_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    domain_eos: dict[str, int] = {}
    for dom in domains:
        chunks = load_domain_val_chunks(data_root, dom, seq_len=seq_len, seqs_per_domain=seqs_per_domain)
        if chunks:
            domain_chunks[dom] = chunks
            domain_eos[dom] = _domain_eos_id(data_root, dom, tok.eos_id)
        else:
            print(f"[WARN] Skipping domain {dom!r}: missing or empty val.bin under {data_root}", flush=True)
    if not domain_chunks:
        raise FileNotFoundError(f"No valid val.bin chunks found under {data_root} for {domains}")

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

        per_mode = {
            mode: evaluate_checkpoint_long_context(
                model,
                domain_chunks=domain_chunks,
                domain_eos=domain_eos,
                byte_table=byte_table,
                batch_size=batch_size,
                device=dev,
                mode=mode,
                seq_chunk_size=seq_chunk_size,
            )
            for mode in modes
        }
        checkpoints_out.append(
            {
                "label": f"{ckpt_path.parent.name}/{ckpt_path.name}@{step}",
                "ckpt": str(ckpt_path),
                "step": step,
                "train_seq_len": int(cfg.seq_len),
                "wall_s": round(time.perf_counter() - t0, 2),
                "modes": per_mode,
            }
        )
    if not checkpoints_out:
        raise FileNotFoundError(f"No readable checkpoints found in {ckpt_paths}")

    return {
        "seq_len": seq_len,
        "seqs_per_domain": seqs_per_domain,
        "domains": list(domain_chunks.keys()),
        "modes": list(modes),
        "position_buckets": [_bucket_label(lo, hi) for lo, hi in POSITION_BUCKETS],
        "domain_doc_stats": {d: domain_doc_stats(c, domain_eos[d]) for d, c in domain_chunks.items()},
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
    parser.add_argument("--seq-len", "--max-seq-len", dest="seq_len", type=int, default=16384)
    parser.add_argument("--seqs-per-domain", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-chunk-size", type=int, default=512)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="window = no doc mask; doc = EOS reset + doc mask",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    out_json = Path(os.path.expandvars(str(args.out_json))) if args.out_json else None
    report = run_long_context_eval(
        ckpt_paths=[Path(os.path.expandvars(str(p))) for p in args.ckpts],
        tokenizer_path=Path(os.path.expandvars(str(args.tokenizer))),
        data_root=Path(os.path.expandvars(str(args.data_root))),
        domains=list(args.domains),
        seq_len=args.seq_len,
        seqs_per_domain=args.seqs_per_domain,
        batch_size=args.batch_size,
        device=args.device,
        seq_chunk_size=args.seq_chunk_size,
        modes=list(args.modes),
    )
    print(format_long_context_markdown(report), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
