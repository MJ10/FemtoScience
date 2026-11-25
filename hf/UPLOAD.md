# Publishing the checkpoints to the Hugging Face Hub

One model repo with the final base model on `main` and the intermediate stages on branches
(Pythia / OLMo style), so `from_pretrained(repo, revision="stage1-185B")` works.

| Local dir (from `scripts/convert_release_job.sh`) | Hub revision |
|---|---|
| `stage3/` | `main` |
| `stage2b/` | `stage2b-230B` |
| `stage2a/` | `stage2a-215B` |
| `stage1/` | `stage1-185B` |

Each directory is ~2.1 GB (bf16 trunk ~1.96 GB + MTP head ~27 MB + tokenizer/remote code).

```bash
REPO=mokshjain/FemtoScience         # decide org / name
ROOT=/path/to/femtoscience_release/hf      # directory with stage1/ stage2a/ stage2b/ stage3/

# 0) model cards (README.md per revision) + refreshed checksums
python scripts/render_model_cards.py --release-root "$ROOT" --repo "$REPO" --code-url https://github.com/MJ10/FemtoScience

# 1) create the repo (private first; flip to public after checking it)
hf auth login
hf repos create "$REPO" --repo-type model --private

# 2) create the stage branches from the initial (empty) commit, before uploading main
hf repos branch create "$REPO" stage1-185B
hf repos branch create "$REPO" stage2a-215B
hf repos branch create "$REPO" stage2b-230B

# 3) upload each stage to its revision
hf upload "$REPO" "$ROOT/stage1"  . --revision stage1-185B  --commit-message "Stage 1 pretrain (185B tokens, 4K)"
hf upload "$REPO" "$ROOT/stage2a" . --revision stage2a-215B --commit-message "Stage 2a midtrain (215B tokens, 4K)"
hf upload "$REPO" "$ROOT/stage2b" . --revision stage2b-230B --commit-message "Stage 2b midtrain (230B tokens, 16K)"
hf upload "$REPO" "$ROOT/stage3"  . --revision main         --commit-message "Stage 3 cooldown: final base (250B tokens, 16K)"

# 4) smoke-test the published repo, then make it public
python examples/generate_hf.py --model "$REPO" --max-new-tokens 32
python examples/generate_hf.py --model "$REPO" --revision stage1-185B --max-new-tokens 32
hf repos settings "$REPO" --no-private    # or via the web UI
```

The `.report.json` files written next to each stage directory contain local paths and are not uploaded.
