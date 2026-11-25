"""Write a README.md model card into each converted stage directory.

    python scripts/render_model_cards.py --release-root out/ [--repo ORG/FemtoScience] [--code-url URL]

Expects sub-directories stage1/ stage2a/ stage2b/ stage3/ produced by femtoscience.convert; refreshes
checksums.sha256 afterwards so it covers README.md too.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "hf" / "MODEL_CARD.md"

STAGES = {
    "stage3": ("main", "**This revision (`main`) is the final base model**: Stage 3 cooldown, 250B tokens, 16K context."),
    "stage2b": (
        "stage2b-230B",
        ("**This revision (`stage2b-230B`) is an intermediate checkpoint**: end of Stage 2b, 230B tokens, 16K "
        "context, before the learning-rate cooldown. Use `main` for the final base model."),
    ),
    "stage2a": (
        "stage2a-215B",
        ("**This revision (`stage2a-215B`) is an intermediate checkpoint**: end of Stage 2a, 215B tokens, 4K "
        "context, before context extension and cooldown. Use `main` for the final base model."),
    ),
    "stage1": (
        "stage1-185B",
        ("**This revision (`stage1-185B`) is an intermediate checkpoint**: end of Stage 1, 185B tokens, 4K "
        "context, constant learning rate (not annealed). Use `main` for the final base model."),
    ),
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, required=True)
    ap.add_argument("--repo", default=None, help="replaces mokshjain/FemtoScience")
    ap.add_argument("--code-url", default=None, help="replaces https://github.com/MJ10/FemtoScience")
    args = ap.parse_args()
    template = TEMPLATE.read_text()
    for stage, (revision, note) in STAGES.items():
        d = args.release_root / stage
        if not d.is_dir():
            print(f"skip {stage}: {d} missing")
            continue
        card = template.replace("{{REVISION_NOTE}}", note)
        if args.repo:
            card = card.replace("mokshjain/FemtoScience", args.repo)
        if args.code_url:
            card = card.replace("https://github.com/MJ10/FemtoScience", args.code_url)
        (d / "README.md").write_text(card)
        files = sorted(p for p in d.iterdir() if p.is_file() and p.name != "checksums.sha256")
        (d / "checksums.sha256").write_text("".join(f"{_sha256(p)}  {p.name}\n" for p in files))
        print(f"{stage} -> revision {revision}: README.md + checksums ({len(files)} files)")


if __name__ == "__main__":
    main()
