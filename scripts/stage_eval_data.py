"""Download everything ``femtoscience.eval_multimodal`` reads into one cache dir (~1.5 GB with Galactica).

Run once on a machine with internet, then point ``--cache-dir`` / ``FEMTOSCIENCE_EVAL_CACHE`` at the
result and set ``HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`` on the compute nodes::

    python scripts/stage_eval_data.py --cache-dir $SCRATCH/femtoscience_eval_cache --galactica

Layout written::

    <cache>/datasets/...                          datasets.load_dataset cache (HF benchmarks)
    <cache>/hf/hub/...                            HF_HOME (Galactica weights, ProteinGym snapshot)
    <cache>/external/proteingym/DMS_substitutions/*.parquet
    <cache>/external/llm_bioseq_probe/data/{confirm,d_set}_sequences.tsv
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

HF_DATASETS: list[tuple[str, str | None]] = [
    ("InstaDeepAI/nucleotide_transformer_downstream_tasks_revised", None),
    ("jablonkagroup/chebi_20", "raw_data"),
    *[
        ("jablonkagroup/ChemBench", s)
        for s in (
            "analytical_chemistry",
            "chemical_preference",
            "general_chemistry",
            "inorganic_chemistry",
            "materials_science",
            "organic_chemistry",
            "physical_chemistry",
            "technical_chemistry",
            "toxicity_and_safety",
        )
    ],
    *[("futurehouse/lab-bench", s) for s in ("SeqQA", "CloningScenarios", "LitQA2", "ProtocolQA", "DbQA", "SuppQA")],
    ("qiaojin/PubMedQA", "pqa_labeled"),
    ("allenai/sciq", None),
]
GALACTICA = ("facebook/galactica-125m", "facebook/galactica-1.3b")
PROTEINGYM_REPO = "OATML-Markslab/ProteinGym_v1"
# LLM-bioseq-probe (github.com/XinmingTu/LLM-bioseq-probe) at the commit used for the README numbers.
BIOSEQ_COMMIT = "1c0eb30ec4aacc672386ec5e8a0d7e9f17e8e649"
BIOSEQ_FILES = ("data/confirm_sequences.tsv", "data/d_set_sequences.tsv")


def stage(cache_dir: Path, *, galactica: bool) -> dict[str, list[str]]:
    cache_dir = cache_dir.expanduser().resolve()
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    done: dict[str, list[str]] = {"ok": [], "failed": []}
    for repo, subset in HF_DATASETS:
        tag = f"{repo}:{subset or 'default'}"
        try:
            load_dataset(repo, name=subset, cache_dir=str(cache_dir / "datasets"))
            done["ok"].append(tag)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {tag}: {exc}", flush=True)
            done["failed"].append(tag)

    pg_out = cache_dir / "external" / "proteingym" / "DMS_substitutions"
    pg_out.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_download(PROTEINGYM_REPO, repo_type="dataset", allow_patterns=["data/DMS_substitutions-*"]))
    for fp in sorted((snap / "data").glob("DMS_substitutions-*.parquet")):
        shutil.copyfile(fp, pg_out / fp.name)
    done["ok"].append(f"{PROTEINGYM_REPO}:DMS_substitutions ({len(list(pg_out.glob('*.parquet')))} shards)")

    for rel in BIOSEQ_FILES:
        dst = cache_dir / "external" / "llm_bioseq_probe" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/XinmingTu/LLM-bioseq-probe/{BIOSEQ_COMMIT}/{rel}"
        urllib.request.urlretrieve(url, dst)
        done["ok"].append(f"llm_bioseq_probe:{rel}")

    if galactica:
        for model_id in GALACTICA:
            snapshot_download(model_id, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"])
            done["ok"].append(model_id)

    (cache_dir / "staging_manifest.json").write_text(json.dumps(done, indent=2))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--galactica", action="store_true", help="Also download the two Galactica baselines")
    args = parser.parse_args()
    done = stage(args.cache_dir, galactica=args.galactica)
    print(json.dumps(done, indent=2))


if __name__ == "__main__":
    main()
