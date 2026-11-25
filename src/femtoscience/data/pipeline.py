"""Multi-source sampling, 65k tokenizer training, and sharded ablation corpus builder."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from femtoscience.data.prepare import (
    _check_hf_download_budget,
    _is_val_doc,
    _iter_local_records,
)
from femtoscience.formatters import format_record
from femtoscience.tokenizer import FemtoScienceTokenizer


def _load_recipe(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text())


def _work_dir(recipe: dict[str, Any]) -> Path:
    return Path(os.path.expandvars(recipe["paths"]["work_dir"]))


def _iter_hf_resilient(
    repo: str, subset: str, split: str, *, max_retries: int = 6
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    name = None if subset == "default" else subset
    yielded = 0
    for attempt in range(max_retries + 1):
        ds = None
        try:
            ds = load_dataset(repo, name=name, split=split, streaming=True)
            stream = ds.skip(yielded) if yielded > 0 else ds
            for row in stream:
                yielded += 1
                yield row
            return
        except Exception as e:
            if attempt >= max_retries:
                raise
            wait = min(60, 2 ** (attempt + 1))
            print(
                f"[retry {attempt + 1}/{max_retries}] {repo}({subset}) failed after {yielded} rows: "
                f"{type(e).__name__}: {str(e)[:120]} — sleeping {wait}s",
                flush=True,
            )
            time.sleep(wait)
        finally:
            del ds


def _iter_source(
    src: dict[str, Any],
    *,
    max_download_gb: float = 50.0,
    scale: float = 1.0,
    approved: bool = False,
) -> Iterable[dict[str, Any]]:
    if src["kind"] == "local":
        p = Path(os.path.expandvars(src["path"]))
        return _iter_local_records([p])
    if src["kind"] == "hf":
        cap = max(1, int(src["max_tokens"] * scale))
        _check_hf_download_budget(src["repo"], src["subset"], cap, max_download_gb, approved=approved)
        return _iter_hf_resilient(src["repo"], src["subset"], src["split"])
    raise ValueError(f"Unsupported source kind: {src['kind']}")


def _sample_one_domain(domain: str, dcfg: dict[str, Any], target_docs: int) -> tuple[str, list[str]]:
    print(f"[sample:start] {domain}", flush=True)
    sources = dcfg["sources"]
    per_src = max(1, math.ceil(target_docs / len(sources)))
    docs: list[str] = []
    for src in sources:
        taken = 0
        for rec in _iter_source(src, scale=0.1):
            for text in format_record(rec, domain):
                docs.append(text[:8192])
                taken += 1
                if taken >= per_src or len(docs) >= target_docs:
                    break
            if taken >= per_src or len(docs) >= target_docs:
                break
        if len(docs) >= target_docs:
            break
    return domain, docs[:target_docs]


def cmd_sample_tokenizer(recipe_path: Path, *, workers: int = 4, force: bool = False) -> Path:
    recipe = _load_recipe(recipe_path)
    out_file = _work_dir(recipe) / "tok_sample.jsonl"
    if out_file.exists() and not force:
        print(f"Tokenizer sample already exists: {out_file} (skipping)", flush=True)
        return out_file

    out_file.parent.mkdir(parents=True, exist_ok=True)
    target_docs = int(recipe["tokenizer"]["docs_per_domain"])
    domains = recipe["domains"]
    tmp = out_file.with_suffix(".jsonl.tmp")

    counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(domains))) as pool, tmp.open("w", encoding="utf-8") as f:
        futs = {pool.submit(_sample_one_domain, dom, dcfg, target_docs): dom for dom, dcfg in domains.items()}
        for fut in as_completed(futs):
            dom, docs = fut.result()
            counts[dom] = len(docs)
            for txt in docs:
                f.write(json.dumps({"domain": dom, "text": txt}, ensure_ascii=False) + "\n")
            print(f"[sample] {dom}: {len(docs)} docs", flush=True)

    tmp.rename(out_file)
    print(f"Saved tokenizer sample ({sum(counts.values())} docs total) -> {out_file}", flush=True)
    return out_file


def cmd_train_tokenizers(recipe_path: Path, *, force: bool = False) -> dict[str, Any]:
    recipe = _load_recipe(recipe_path)
    wdir = _work_dir(recipe)
    sample_file = wdir / "tok_sample.jsonl"
    if not sample_file.exists():
        raise FileNotFoundError(f"Missing {sample_file}; run sample-tokenizer first")

    vocab_size = int(recipe["tokenizer"]["vocab_size"])
    tok_root = wdir / "tokenizers"
    modal_dir = tok_root / "femtoscience_65k_modal"
    plain_dir = tok_root / "femtoscience_65k_plain"

    def _iter_texts() -> Iterable[str]:
        with sample_file.open("r", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]

    if force or not (modal_dir / "tokenizer.json").exists():
        print("Training modality_aware 65k tokenizer...", flush=True)
        tok_modal = FemtoScienceTokenizer.train(_iter_texts(), vocab_size=vocab_size, mode="modality_aware")
        tok_modal.save(modal_dir)
    else:
        tok_modal = FemtoScienceTokenizer.load(modal_dir)

    if force or not (plain_dir / "tokenizer.json").exists():
        print("Training plain_bpe 65k tokenizer...", flush=True)
        tok_plain = FemtoScienceTokenizer.train(_iter_texts(), vocab_size=vocab_size, mode="plain_bpe")
        tok_plain.save(plain_dir)
    else:
        tok_plain = FemtoScienceTokenizer.load(plain_dir)

    by_dom: dict[str, list[str]] = defaultdict(list)
    with sample_file.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if len(by_dom[obj["domain"]]) < 200:
                by_dom[obj["domain"]].append(obj["text"])

    report: dict[str, Any] = {
        "modal_hash": tok_modal.content_hash(),
        "plain_hash": tok_plain.content_hash(),
        "vocab_size": vocab_size,
        "domains": {},
    }
    print("\n| Domain | Bytes | Modal Tokens | Plain Tokens | Modal B/tok | Plain B/tok | Tok Ratio (M/P) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for dom, docs in sorted(by_dom.items()):
        total_bytes = sum(len(d.encode("utf-8")) for d in docs)
        m_toks = sum(len(tok_modal.encode(d)) for d in docs)
        p_toks = sum(len(tok_plain.encode(d)) for d in docs)
        m_bpt = total_bytes / max(1, m_toks)
        p_bpt = total_bytes / max(1, p_toks)
        ratio = m_toks / max(1, p_toks)
        report["domains"][dom] = {
            "bytes": total_bytes,
            "modal_tokens": m_toks,
            "plain_tokens": p_toks,
            "modal_bytes_per_tok": m_bpt,
            "plain_bytes_per_tok": p_bpt,
            "token_ratio": ratio,
        }
        print(
            f"| {dom} | {total_bytes:,} | {m_toks:,} | {p_toks:,} | {m_bpt:.2f} | {p_bpt:.2f} | {ratio:.3f} |"
        )

    (tok_root / "compression_report.json").write_text(json.dumps(report, indent=2))
    return report


def _build_one_domain(
    domain: str,
    dcfg: dict[str, Any],
    tok_dir: Path,
    out_dir: Path,
    *,
    scale: float,
    shard_tokens: int,
    val_permille: int = 5,
    batch_size: int = 512,
    approved: bool = False,
) -> dict[str, Any]:
    domain_dir = out_dir / domain
    manifest_path = domain_dir / "manifest.json"
    if manifest_path.exists():
        print(f"[build] {domain}: manifest exists, skipping", flush=True)
        return json.loads(manifest_path.read_text())

    print(f"[build:start] {domain} (scale={scale})", flush=True)
    tok = FemtoScienceTokenizer.load(tok_dir)
    if tok.vocab_size > 65536:
        raise ValueError(f"vocab_size={tok.vocab_size} exceeds uint16")
    domain_dir.mkdir(parents=True, exist_ok=True)
    val_cap = int(dcfg.get("val_tokens", 2_000_000))
    progress_path = domain_dir / "progress.json"
    val_path = domain_dir / "val.bin"

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_shards: list[dict[str, Any]] = []
    shard_idx = 0
    total_train = 0
    total_val = 0
    num_docs = 0
    completed_sources = 0
    src_stats: list[dict[str, Any]] = []

    if progress_path.exists():
        prog = json.loads(progress_path.read_text())
        completed_sources = int(prog["completed_sources"])
        shard_idx = int(prog["shard_idx"])
        total_train = int(prog["total_train"])
        total_val = int(prog["total_val"])
        num_docs = int(prog["num_docs"])
        train_shards = list(prog["train_shards"])
        src_stats = list(prog["src_stats"])
        for old_shard in domain_dir.glob("train_*.bin"):
            try:
                idx = int(old_shard.stem.split("_")[1])
                if idx >= shard_idx:
                    old_shard.unlink()
            except (IndexError, ValueError):
                pass
        if val_path.exists():
            with val_path.open("r+b") as vf:
                vf.truncate(total_val * 2)
        else:
            total_val = 0
        print(
            f"[resume:{domain}] resuming from source {completed_sources}/{len(dcfg['sources'])} "
            f"(train={total_train:,}, val={total_val:,}, shards={shard_idx})",
            flush=True,
        )
    else:
        val_path.unlink(missing_ok=True)
        val_path.write_bytes(b"")

    def _flush_shard() -> None:
        nonlocal shard_idx, total_train
        if not train_buf:
            return
        take = train_buf[:shard_tokens]
        del train_buf[:shard_tokens]
        fname = f"train_{shard_idx:05d}.bin"
        tmp = domain_dir / (fname + ".tmp")
        np.asarray(take, dtype=np.uint16).tofile(tmp)
        tmp.rename(domain_dir / fname)
        train_shards.append({"file": fname, "tokens": len(take)})
        total_train += len(take)
        shard_idx += 1

    sources = dcfg["sources"]
    total_cap = sum(max(1, int(s["max_tokens"] * scale)) for s in sources)

    for s_idx, src in enumerate(sources):
        if s_idx < completed_sources:
            continue
        src_cap = max(1, int(src["max_tokens"] * scale))
        src_val_cap = max(64_000, int(val_cap * src_cap / max(1, total_cap)))
        src_toks = 0
        src_val_toks = 0
        src_docs = 0
        pending_docs: list[str] = []

        def _flush_batch(docs: list[str] = pending_docs, cap: int = src_cap, sval_cap: int = src_val_cap) -> None:
            nonlocal num_docs, src_docs, src_toks, src_val_toks, total_val
            if not docs:
                return
            for doc, toks in zip(docs, tok.encode_batch(docs, add_eos=True)):
                if not toks:
                    continue
                num_docs += 1
                src_docs += 1
                src_toks += len(toks)
                if (
                    src_val_toks < sval_cap
                    and total_val < val_cap
                    and _is_val_doc(doc, val_permille, num_docs - 1, min_val_docs=1)
                ):
                    val_buf.extend(toks)
                    src_val_toks += len(toks)
                    total_val += len(toks)
                else:
                    train_buf.extend(toks)
                    while len(train_buf) >= shard_tokens:
                        _flush_shard()
                if src_toks >= cap:
                    break
            docs.clear()

        for rec in _iter_source(src, scale=scale, approved=approved):
            for doc in format_record(rec, domain):
                pending_docs.append(doc)
                if len(pending_docs) >= batch_size:
                    _flush_batch()
                    if src_toks >= src_cap:
                        break
            if src_toks >= src_cap:
                break

        _flush_batch()
        while train_buf:
            _flush_shard()
        if val_buf:
            with val_path.open("ab") as vf:
                vf.write(np.asarray(val_buf, dtype=np.uint16).tobytes())
            val_buf.clear()

        label = src.get("repo") or src.get("path")
        src_stats.append({"source": label, "tokens": src_toks, "docs": src_docs, "val_tokens": src_val_toks})
        print(
            f"[build:{domain}] ({s_idx + 1}/{len(sources)}) {label} -> "
            f"{src_toks:,} toks ({src_docs:,} docs, val={src_val_toks:,})",
            flush=True,
        )

        prog_tmp = domain_dir / "progress.json.tmp"
        prog_tmp.write_text(
            json.dumps(
                {
                    "completed_sources": s_idx + 1,
                    "shard_idx": shard_idx,
                    "total_train": total_train,
                    "total_val": total_val,
                    "num_docs": num_docs,
                    "train_shards": train_shards,
                    "src_stats": src_stats,
                },
                indent=2,
            )
        )
        prog_tmp.rename(progress_path)

    manifest = {
        "domain": domain,
        "dtype": "uint16",
        "vocab_size": tok.vocab_size,
        "tokenizer_hash": tok.content_hash(),
        "eos_id": tok.eos_id,
        "num_docs": num_docs,
        "train_tokens": total_train,
        "val_tokens": total_val,
        "train_shards": train_shards,
        "val_shard": {"file": "val.bin", "tokens": total_val},
        "sources": src_stats,
    }
    man_tmp = domain_dir / "manifest.json.tmp"
    man_tmp.write_text(json.dumps(manifest, indent=2))
    man_tmp.rename(manifest_path)
    progress_path.unlink(missing_ok=True)
    return manifest


def cmd_build_shards(
    recipe_path: Path,
    *,
    tokenizer_dir: Path,
    out_dir: Path,
    scale: float = 1.0,
    shard_tokens: int = 100_000_000,
    val_permille: int = 5,
    workers: int = 4,
    domains: list[str] | None = None,
    approved: bool = False,
) -> list[dict[str, Any]]:
    recipe = _load_recipe(recipe_path)
    selected = {
        k: v for k, v in recipe["domains"].items() if domains is None or k in domains
    }
    manifests: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(selected))) as pool:
        futs = {
            pool.submit(
                _build_one_domain,
                dom,
                dcfg,
                tokenizer_dir,
                out_dir,
                scale=scale,
                shard_tokens=shard_tokens,
                val_permille=val_permille,
                approved=approved,
            ): dom
            for dom, dcfg in selected.items()
        }
        for fut in as_completed(futs):
            dom = futs[fut]
            m = fut.result()
            manifests.append(m)
            print(
                f"[done:{dom}] train={m['train_tokens']:,} val={m['val_tokens']:,} docs={m['num_docs']:,}",
                flush=True,
            )
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="FemtoScience multi-source data pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("sample-tokenizer", "train-tokenizers", "build-shards", "all"):
        p = sub.add_parser(name)
        p.add_argument("--recipe", type=Path, default=Path("configs/ablation_recipe.toml"))
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--force", action="store_true")
        if name == "build-shards":
            p.add_argument("--tokenizer", type=Path, required=True)
            p.add_argument("--out-dir", type=Path, required=True)
            p.add_argument("--scale", type=float, default=1.0)
            p.add_argument("--shard-tokens", type=int, default=100_000_000)
            p.add_argument("--val-permille", type=int, default=5)
            p.add_argument("--domains", nargs="+", default=None)
            p.add_argument("--approve-large-downloads", action="store_true")

    args = parser.parse_args()
    if args.cmd == "sample-tokenizer":
        cmd_sample_tokenizer(args.recipe, workers=args.workers, force=args.force)
    elif args.cmd == "train-tokenizers":
        cmd_train_tokenizers(args.recipe, force=args.force)
    elif args.cmd == "build-shards":
        cmd_build_shards(
            args.recipe,
            tokenizer_dir=Path(os.path.expandvars(str(args.tokenizer))),
            out_dir=Path(os.path.expandvars(str(args.out_dir))),
            scale=args.scale,
            shard_tokens=args.shard_tokens,
            val_permille=args.val_permille,
            workers=args.workers,
            domains=args.domains,
            approved=args.approve_large_downloads,
        )
    elif args.cmd == "all":
        recipe = _load_recipe(args.recipe)
        wdir = _work_dir(recipe)
        cmd_sample_tokenizer(args.recipe, workers=args.workers, force=args.force)
        cmd_train_tokenizers(args.recipe, force=args.force)
        cmd_build_shards(
            args.recipe,
            tokenizer_dir=wdir / "tokenizers" / "femtoscience_65k_modal",
            out_dir=wdir / "ablation_v1_modal",
            scale=1.0,
            shard_tokens=50_000_000,
            val_permille=20,
            workers=args.workers,
        )
        cmd_build_shards(
            args.recipe,
            tokenizer_dir=wdir / "tokenizers" / "femtoscience_65k_plain",
            out_dir=wdir / "ablation_v1_plain",
            scale=0.25,
            shard_tokens=50_000_000,
            val_permille=20,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
