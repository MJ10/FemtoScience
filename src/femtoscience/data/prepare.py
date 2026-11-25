"""Streaming data preparation into uint16 token shards with train/val splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from femtoscience.formatters import format_record
from femtoscience.tokenizer import FemtoScienceTokenizer


def _iter_local_records(paths: list[Path]) -> Iterable[dict[str, Any]]:
    expanded: list[Path] = []
    for p in paths:
        if p.is_dir():
            expanded.extend(sorted(p.rglob("*.parquet")))
            expanded.extend(sorted(p.rglob("*.jsonl")))
            expanded.extend(sorted(p.rglob("*.txt")))
        else:
            expanded.append(p)

    for fp in expanded:
        if fp.suffix == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=2048):
                yield from batch.to_pylist()
        elif fp.suffix == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        elif fp.suffix == ".txt":
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for chunk in text.split("\n\n\n"):
                if chunk.strip():
                    yield {"text": chunk}


def _is_hf_offline() -> bool:
    return (
        os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
        or os.environ.get("HF_DATASETS_OFFLINE", "").strip() == "1"
    )


def _check_hf_download_budget(
    repo: str, subset: str, max_tokens: int | None, max_download_gb: float, approved: bool
) -> None:
    if approved or _is_hf_offline():
        return
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id=repo, files_metadata=True, timeout=20)
    siblings = info.siblings or []
    data_exts = (".parquet", ".jsonl", ".zst", ".arrow", ".tar", ".gz")
    matched = [
        s for s in siblings if s.rfilename.endswith(data_exts) and (subset == "default" or subset in s.rfilename)
    ]
    if not matched:
        matched = [s for s in siblings if s.rfilename.endswith(data_exts)]
    repo_gb = sum((s.size or 0) for s in matched) / (1024**3)

    # Estimate bytes streamed when capped by max_tokens (~5 bytes/token raw text, ~2 bytes/token compressed).
    est_gb = repo_gb if max_tokens is None else min(repo_gb, (max_tokens * 5.0) / (1024**3))
    if est_gb > max_download_gb:
        raise RuntimeError(
            f"Estimated download for {repo} ({subset}) is {est_gb:.1f} GB "
            f"(repo subset size {repo_gb:.1f} GB) > limit {max_download_gb:.1f} GB. "
            "Ask user for approval and pass --approved-large-download to proceed."
        )


def _iter_hf_records(repo: str, subset: str, split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    name = None if subset == "default" else subset
    ds = load_dataset(repo, name=name, split=split, streaming=not _is_hf_offline())
    yield from ds


def _iter_synthetic_smoke_records(domain: str, count: int) -> Iterable[dict[str, Any]]:
    for i in range(count):
        if domain == "papers":
            yield {
                "title": f"Quantum Catalysis Study {i}",
                "abstract": f"We investigate reaction step {i} using variational solvers.",
                "body": f"Following prior work [1], energy converged to -{i % 9}.{i % 7} Hartree.",
                "references": {"1": "Vaswani et al. 2017"},
            }
        elif domain == "chemistry":
            yield {
                "smiles": "CC(=O)Oc1ccccc1C(=O)O" if i % 2 == 0 else "CCO",
                "selfies": "[C][C][=Branch1][C][=O][O][C][=C][C][=C][C][=C][Ring1][=Branch1][C][=Branch1][C][=O][O]",
                "text": f"Sample {i} exhibits logP = {1 + (i % 5)}.{(i * 3) % 10}.",
            }
        elif domain == "proteins":
            seq = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
            yield {
                "sequence": seq,
                "name": f"SynthEnzyme-{i}",
                "organism": "Escherichia coli",
                "function": f"Catalyzes phosphorylation cycle {i}.",
            }
        elif domain == "dna":
            yield {
                "sequence": ("ATGCGATACGCTAGCTAGCATCGATCGATGCTAGCTAGCATCGATCG" * 4),
                "description": f"Genomic locus {i}",
            }
        elif domain == "code":
            yield {
                "language": "python",
                "code": f"def solve_{i}(x: float) -> float:\n    return x * {1 + (i % 7)} + 0.5\n",
            }
        elif domain == "agentic":
            yield {
                "messages": [
                    {"role": "user", "content": f"Compute molar mass for sample {i}."},
                    {
                        "role": "assistant",
                        "thinking": f"Step {i}: invoke rdkit_calc tool.",
                        "tool_calls": [{"name": "rdkit_calc", "arguments": {"smiles": "CCO"}}],
                    },
                    {"role": "tool", "content": '{"mw": 46.07}'},
                    {"role": "assistant", "content": "The molar mass is 46.07 g/mol."},
                ]
            }
        else:
            yield {
                "text": f"Scientific reasoning example {i}: balancing mass and energy conservation."
            }


def _is_val_doc(doc: str, val_permille: int, doc_idx: int, min_val_docs: int) -> bool:
    if doc_idx < min_val_docs:
        return True
    h = hashlib.blake2b(doc.encode("utf-8", errors="ignore"), digest_size=2).digest()
    bucket = int.from_bytes(h, "little") % 1000
    return bucket < val_permille


def prepare_domain_shards(
    *,
    domain: str,
    tokenizer: FemtoScienceTokenizer,
    out_dir: Path,
    records: Iterable[dict[str, Any]],
    shard_tokens: int = 100_000_000,
    val_tokens: int = 1_000_000,
    max_tokens: int | None = None,
    val_permille: int = 5,
    min_val_docs: int = 2,
) -> dict[str, Any]:
    """Tokenize records and write uint16 train_*.bin, val.bin, and manifest.json."""
    if tokenizer.vocab_size > 65536:
        raise ValueError(f"vocab_size={tokenizer.vocab_size} exceeds uint16 max (65536)")

    domain_dir = out_dir / domain
    domain_dir.mkdir(parents=True, exist_ok=True)

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_shards: list[dict[str, Any]] = []
    shard_idx = 0
    total_train_tokens = 0
    total_val_tokens = 0
    num_docs = 0

    def _flush_train_shard() -> None:
        nonlocal shard_idx, total_train_tokens
        if not train_buf:
            return
        take = train_buf[:shard_tokens]
        del train_buf[:shard_tokens]
        fname = f"train_{shard_idx:05d}.bin"
        tmp = domain_dir / (fname + ".tmp")
        dst = domain_dir / fname
        np.asarray(take, dtype=np.uint16).tofile(tmp)
        tmp.rename(dst)
        train_shards.append({"file": fname, "tokens": len(take)})
        total_train_tokens += len(take)
        shard_idx += 1

    pbar = tqdm(records, desc=f"prepare[{domain}]", unit="rec")
    for rec in pbar:
        docs = format_record(rec, domain)
        for doc in docs:
            toks = tokenizer.encode(doc, add_eos=True)
            if not toks:
                continue
            num_docs += 1
            to_val = total_val_tokens < val_tokens and _is_val_doc(
                doc, val_permille, num_docs - 1, min_val_docs
            )
            if to_val:
                val_buf.extend(toks)
                total_val_tokens += len(toks)
            else:
                train_buf.extend(toks)
                while len(train_buf) >= shard_tokens:
                    _flush_train_shard()

            if max_tokens is not None and (total_train_tokens + len(train_buf) + total_val_tokens) >= max_tokens:
                break
        if max_tokens is not None and (total_train_tokens + len(train_buf) + total_val_tokens) >= max_tokens:
            break

    while train_buf:
        _flush_train_shard()

    val_file = "val.bin"
    val_tmp = domain_dir / (val_file + ".tmp")
    np.asarray(val_buf, dtype=np.uint16).tofile(val_tmp)
    val_tmp.rename(domain_dir / val_file)

    manifest = {
        "domain": domain,
        "dtype": "uint16",
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_hash": tokenizer.content_hash(),
        "eos_id": tokenizer.eos_id,
        "num_docs": num_docs,
        "train_tokens": total_train_tokens,
        "val_tokens": len(val_buf),
        "train_shards": train_shards,
        "val_shard": {"file": val_file, "tokens": len(val_buf)},
    }
    (domain_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 token shards for a domain")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-paths", type=Path, nargs="+", default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--hf-subset", type=str, default="default")
    parser.add_argument("--hf-split", type=str, default="train")
    parser.add_argument("--synthetic-smoke-docs", type=int, default=None)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-download-gb", type=float, default=50.0)
    parser.add_argument("--approved-large-download", action="store_true")
    args = parser.parse_args()

    tok = FemtoScienceTokenizer.load(args.tokenizer)
    if args.synthetic_smoke_docs is not None:
        records = _iter_synthetic_smoke_records(args.domain, args.synthetic_smoke_docs)
    elif args.local_paths:
        records = _iter_local_records(args.local_paths)
    elif args.hf_repo:
        _check_hf_download_budget(
            args.hf_repo,
            args.hf_subset,
            args.max_tokens,
            args.max_download_gb,
            args.approved_large_download,
        )
        records = _iter_hf_records(args.hf_repo, args.hf_subset, args.hf_split)
    else:
        raise ValueError("Provide --local-paths, --hf-repo, or --synthetic-smoke-docs")

    manifest = prepare_domain_shards(
        domain=args.domain,
        tokenizer=tok,
        out_dir=args.out_dir,
        records=records,
        shard_tokens=args.shard_tokens,
        val_tokens=args.val_tokens,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
