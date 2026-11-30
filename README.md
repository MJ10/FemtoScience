# FemtoScience — pretraining release

FemtoScience is a small, open, from-scratch scientific language model in the spirit of
[Galactica](https://arxiv.org/abs/2211.09085): a **994M-total / 229M-active-parameter Mixture-of-Experts**
transformer with a **modality-aware 65k tokenizer** (atomic amino-acid / nucleotide / SMILES / SELFIES
tokens), pretrained on **250B tokens** in three stages that extend the context from **4K to 16K**.

This directory is the self-contained code for everything **up to the end of pretraining**:
tokenizer → corpus sharding → Stage 1 pretrain → Stage 2a/2b midtrain → Stage 3 cooldown → evaluation
→ checkpoint conversion. Post-training (SFT, preference optimisation, RL) is not part of this release.

| | |
|---|---|
| Weights | `mokshjain/FemtoScience` on the Hugging Face Hub — `main` = Stage 3 (final base, 16K); revisions `stage1-185B`, `stage2a-215B`, `stage2b-230B` |
| Final 16K val BPB (8 domains) | **0.6494** (loss 1.5027 nats/token, PPL 4.49) |
| CORE (22 tasks, centered) | **0.2510** |
| License | MIT (code and weights) — see [LICENSE](LICENSE) |

---

## Architecture

| | FemtoScience (`configs/models.toml: femtoscience_1b_moe`) |
|---|---|
| Parameters | 994.04M total (980.41M without the MTP head) · **229.10M active per token** (161.99M non-embedding) |
| Layers / width | 16 layers, `d_model=1024` |
| Attention | GQA, 16 query / 4 KV heads (`head_dim=64`), QK-Norm, element-wise sigmoid output gate (G1) after SDPA, RoPE `theta=1e6` |
| FFN | layer 0: dense SwiGLU (`d_ff=2560`); layers 1–15: MoE with 1 shared expert (`d_ff=512`) + 64 routed experts (`d_ff=256`), top-6, sigmoid router |
| Load balancing | auxiliary-loss-free per-expert bias (`moe_bias_lr=1e-3`) + tiny sequence-level aux loss (`1e-4`); bias frozen in Stage 3 |
| Objective | next-token CE + multi-token prediction (MTP-1, depth-1 head, weight 0.3) |
| Vocabulary | 65,536 (fits `uint16` shards), untied input/output embeddings |
| Context | 4,096 (Stages 1–2a) → 16,384 (Stages 2b–3) with packed-document masking (FlexAttention) |

The MTP head is used only as a training signal and for optional lossless speculative decoding
(`femtoscience.infer.generate_mtp_speculative`); the HF bundle ships it as a separate `mtp.safetensors`.

### Modality-aware tokenizer

Byte-level BPE (65,536 entries) with single-digit splitting plus span-aware atomic tokenisation:

| Span | Tokenisation |
|---|---|
| `[START_AMINO]…[END_AMINO]` | one token per residue (`[AA:A]` … `[AA:Z]`, `[AA:*]`) |
| `[START_DNA]…[END_DNA]` | one token per base (`[DNA:A/C/G/T/U/N]`) |
| `[START_SMILES]…[END_SMILES]` | regex atom / bond / ring tokens (`[SMI:…]`) |
| `[START_SELFIES]…[END_SELFIES]` | bracketed SELFIES symbols (`[SF:…]`) |
| `[START_REF]…[END_REF]` | citation spans |

Chat / agent markers (`<|im_start|>`, `<|think|>`, `<|tool_call|>`, `<|code_exec|>`, FIM tokens, …) are
reserved in the vocabulary. Note: most chemistry in the pretraining corpus appears as **plain-text SMILES**
inside prose; protein and DNA spans were tokenised atomically.

## Data

`corpus_v1_modal`: **116.38B unique training tokens** (+31.97M held-out validation tokens) from 57 public
sources across 8 domains, tokenised into 1,186 `uint16` shards of 100M tokens. Each stage samples domains
with fixed weights (`configs/data_mix.toml`); sources and per-source token caps are in
`configs/corpus_v1_recipe.toml`.

| Domain | Unique tokens (B) | Stage 1 | Stage 2 | Stage 3 | Tokens seen (B) | Epochs |
|---|---:|---:|---:|---:|---:|---:|
| papers (arXiv, PubMed, bio/med/chemRxiv, EuroPMC) | 28.91 | 34% | 24% | 15% | 76.7 | 2.65 |
| stem_edu (FineWeb-Edu, FinePDFs-Edu, Wikipedia, ClimbMix) | 25.11 | 25% | 12% | 8% | 53.2 | 2.12 |
| math (FineMath, InfiWebMath, TinyGSM) | 18.39 | 14% | 18% | 20% | 38.0 | 2.07 |
| code (Python, shell, Jupyter, Stack-v2-edu, chemistry code) | 14.74 | 12% | 16% | 15% | 32.4 | 2.20 |
| chemistry (ChemPile education / reasoning / LIFT / papers) | 8.17 | 7% | 8% | 12% | 18.9 | 2.32 |
| proteins (UniRef50, SwissProt + Pfam, protein2text) | 7.96 | 4% | 4% | 4% | 10.0 | 1.26 |
| dna (OpenGenome2 slice) | 5.00 | 2% | 2% | 1% | 4.8 | 0.96 |
| agentic (OpenThoughts3, MegaScience, Toucan, SWE-smith, terminal / function-calling traces) | 8.11 | 2% | 16% | 25% | 15.9 | 1.96 |
| **Total** | **116.38** | 185B | 45B | 20B | **250.0** | ~2.15 |

21 sources were read from pre-downloaded local Parquet mirrors (`kind = "local"` entries, rooted at
`$FEMTOSCIENCE_RAW_DIR`): FineWeb-Edu, FinePDFs-Edu, Wikipedia, ClimbMix, FineMath, TinyGSM, Stack-v2-edu
Python/shell, terminal and function-calling traces, smol-smoltalk and synthetic search/execution traces.
[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) lists the upstream repository, files, filters and license of
each one. Licenses differ per source (ClimbMix, for example, is CC-BY-NC-4.0); check the upstream cards before
redistributing a rebuilt corpus.

## Training recipe

All stages: 8 GPUs (H200), bf16 autocast, `torch.compile`, DDP, **1,048,576 tokens/step**, Muon + AdamW
(`lr=6e-4` for AdamW groups, `muon_lr=1.2e-3`, weight decay 0.1, grad clip 1.0). Muon orthogonalises 2-D
hidden matrices and the stacked 3-D routed-expert tensors (Newton–Schulz, Moonlight RMS scaling
`0.2·sqrt(max(fan_out, fan_in))`); embeddings, `lm_head`, router, norms and biases use AdamW.
The LR follows a warmup–stable–decay (WSD) schedule split across stages; each stage starts from the
previous stage's final checkpoint with optimizer state and resets its step counter.

| Stage | Tokens (cum.) | Context | Mix | Steps | Batch × GA × T | LR schedule | Other |
|---|---|---|---|---:|---|---|---|
| 1 Pretrain | 185B (185B) | 4,096 | `stage1_pretrain` | 176,429 | 16 × 2 × 4096 | 2,000-step warmup, then flat | — |
| 2a Midtrain | 30B (215B) | 4,096 | `stage2_midtrain` | 28,610 | 16 × 2 × 4096 | flat | — |
| 2b Midtrain | 15B (230B) | 16,384 | `stage2_midtrain` | 14,305 | 4 × 2 × 16384 | 200-step re-warmup, flat | `--doc-mask` |
| 3 Cooldown | 20B (250B) | 16,384 | `stage3_anneal` | 19,073 | 4 × 2 × 16384 | `1_minus_sqrt` decay 1 → 0 | `--doc-mask`, `--moe-bias-lr 0` |

Context extension needs no RoPE rescaling: `rope_theta=1e6` is used from step 0 and the RoPE tables are
simply extended to the new length. Throughput was ~1.05M tok/s at 4K and ~0.73M tok/s at 16K on one
8×H200 node (~77 wall-clock hours in total). The first ~67k steps of Stage 1 used batch 8 × GA 4
(same tokens/step) before a throughput optimisation switched to 16 × 2.

## Results (base model)

### Held-out bits per byte, end of each stage

Validation is an 8-domain held-out set (131k tokens per domain, weighted with the `ablation_2b` mix);
Stages 2b and 3 are evaluated at 16K with document masking.

| Checkpoint | overall | papers | stem_edu | math | code | chemistry | proteins | dna | agentic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 (185B, 4K) | 0.7354 | 0.7126 | 0.8222 | 0.5144 | 0.5335 | 0.6304 | 1.5325 | 1.8190 | 0.3845 |
| Stage 2a (215B, 4K) | 0.7321 | 0.7174 | 0.8438 | 0.5050 | 0.5145 | 0.6295 | 1.5222 | 1.8179 | 0.2959 |
| Stage 2b (230B, 16K) | 0.7166 | 0.6861 | 0.7983 | 0.5110 | 0.5135 | 0.6195 | 1.6229 | 1.8257 | 0.2755 |
| **Stage 3 (250B, 16K)** | **0.6494** | **0.6384** | **0.7482** | **0.4490** | **0.4594** | **0.5153** | **1.3556** | **1.8110** | **0.1984** |

### Long context (BPB in the 12K–16K position bucket of 16K windows)

| Domain | Stage 1 (trained at 4K) | Stage 3 (16K) | Stage 1, doc-masked | Stage 3, doc-masked |
|---|---:|---:|---:|---:|
| papers | 0.6433 | **0.5415** | 0.6029 | **0.5367** |
| code | 0.6431 | **0.4640** | 0.5361 | **0.4508** |
| stem_edu | 0.8251 | **0.7411** | 0.7660 | **0.7337** |
| dna | — | — | 1.7760 | **1.7542** |

(`scripts/eval_long_context.py`, 8 × 16,384-token windows per domain, bucketed by offset in the window.
The first two columns score packed windows without document masking, so late positions can attend across
document boundaries; DNA is omitted there because its windows span unrelated genome slices. The
doc-masked columns (`--modes doc`) reset attention at every EOS, as in Stage 2b/3 training. With the mask,
DNA BPB is flat at 1.75–1.85 in every bucket and Stage 3 is better than Stage 1 in each. Most documents are
shorter than 12K tokens (every DNA document is 4,099 tokens, the longest code document 9,191), so the
doc-masked 12K–16K bucket mostly measures late window positions inside shorter documents;
`--modes doc` also reports BPB by position inside the document, with token counts.)

### CORE (22 tasks, centered accuracy, zero prompt prefix)

**0.2510** at Stage 3 (reference: GPT-2 XL 1.5B dense = 0.2565). Selected tasks: ARC-Easy 0.531,
BIG-bench operators 0.510, BIG-bench CS algorithms 0.464, SQuAD 0.445, LAMBADA 0.398, PIQA 0.372.
Progression during Stage 1: 0.169 (25k steps) → 0.198 (50k) → 0.208 (75k) → 0.191 (100k) → **0.251 (Stage 3)**.

### Scientific probes vs Galactica

| Model | Active params | Protein bits ↑ | ProteinGym DMS ρ ↑ | DNA MCC ↑ | SMILES valid, tagged ↑ | SMILES valid, plain ↑ | ChemBench ↑ | LAB-Bench ↑ | PubMedQA ↑ | SciQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Galactica-125M | 125M | 0.0597 | -0.0029 | 0.4395 | **41.25%** | 8.75% | 0.2643 | 0.1850 | 0.5350 | 0.5900 |
| Galactica-1.3B | 1,315M | 0.0762 | 0.0202 | 0.4621 | 35.0% | 7.5% | **0.3240** | **0.2479** | 0.5550 | **0.7450** |
| FemtoScience Stage 1 | 229M | 0.2015 | 0.0814 | 0.4543 | 6.25% | **33.75%** | 0.2812 | 0.2258 | **0.5600** | 0.7000 |
| FemtoScience Stage 3 | 229M | **0.2260** | **0.1031** | **0.4751** | 1.25% | 22.5% | 0.3094 | 0.2334 | 0.4050 | 0.7000 |

SMILES columns are RDKit validity of greedy completions of half-molecules from ChEBI-20, either inside `[START_SMILES]` tags or as plain text after "SMILES:". Galactica was trained with tagged SMILES and wins there; FemtoScience saw almost all of its chemistry as plain-text SMILES in prose and wins on plain prompts. An earlier version of this table reported bracket/ring balance instead (Galactica 0.79/0.84, FemtoScience 0.20/0.23).

Numbers are from the project's evaluation logs, produced by the harness in
`src/femtoscience/eval_multimodal.py` (base prompt `Question: …\nAnswer:`, zero-shot; `scripts/stage_eval_data.py`
stages the benchmark data and `scripts/eval_base_job.sh` runs the full table). A re-run on different GPUs and
torch versions reproduces the likelihood probes within 3e-4 and the multiple-choice columns within 1.5 points
(1–3 near-tied items per subset).

### Design ablations (149M-total proxy, 262M tokens, val BPB, lower is better)

| Change vs baseline (1.0035) | Δ BPB |
|---|---:|
| AdamW everywhere instead of Muon + AdamW | +0.0504 |
| No QK-Norm / no G1 output gate | +0.0145 |
| No MTP-1 | +0.0121 |
| Plain BPE tokenizer instead of modality-aware | +0.0036 (chemistry −0.047, DNA −0.054 for modal) |
| Galactica-2022-style mix (83% papers) instead of the 8-domain mix | +0.1294 |
| 64 experts top-8 instead of 32 top-4 (iso-param) | −0.0012 |

---

## Quickstart

```bash
uv sync --extra hf            # or: pip install -e ".[hf]"
```

Native loader (works for a release directory, a Hub repo, or a raw training `.pt`):

```python
import torch
from femtoscience.hub import cast_for_inference, load_pretrained
from femtoscience.infer import generate_cached
from femtoscience.tokenizer import FemtoScienceTokenizer

path = "path/to/stage3"                       # or huggingface_hub.snapshot_download("mokshjain/FemtoScience")
model, _ = load_pretrained(path, "cuda")
model = cast_for_inference(model, torch.bfloat16).eval()   # keeps MoE routing biases in fp32
tok = FemtoScienceTokenizer.load(path)
prompt = tok.encode("Aspirin, [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES], is", add_bos=False)
out = generate_cached(model, [prompt], max_new_tokens=64, eos_id=tok.eos_id, device="cuda")[0]
print(tok.decode(out))
```

Transformers (remote code, no `femtoscience` install needed; full script in `examples/generate_hf.py`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("mokshjain/FemtoScience", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("mokshjain/FemtoScience", trust_remote_code=True, dtype="bfloat16")
ids = tok("Aspirin, [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES], is", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0]))
```

The remote code uses transformers' standard `DynamicCache` and `GenerationMixin`, so `model.generate()`
works as for any causal LM, including sampling and left-padded batches. Prompts should not start with a BOS
token: pretraining packed documents as `doc <eos> doc <eos> …`. In `config.json` the router's experts per
token is `num_experts_per_tok` and the MTP flag is `mtp_head`, because transformers reserves `top_k` and
`use_mtp` for generation. Tested with transformers 4.57 and 5.24.

## Reproducing pretraining

Paths are configured through environment variables; nothing in the code is tied to a cluster.

| Variable | Meaning |
|---|---|
| `FEMTOSCIENCE_DATA_DIR` | working directory for tokenizer samples, tokenizers and shards |
| `FEMTOSCIENCE_RAW_DIR` | root of local Parquet mirrors used by `kind = "local"` sources |
| `FEMTOSCIENCE_DATA_ROOT` | the sharded corpus (`$FEMTOSCIENCE_DATA_DIR/corpus_v1_modal`) |
| `FEMTOSCIENCE_TOKENIZER` | tokenizer directory |
| `FEMTOSCIENCE_RUNS` | run / checkpoint directory |
| `FEMTOSCIENCE_EVAL_BUNDLE` | CORE `eval_bundle` directory |
| `SBATCH_EXTRA` | extra `sbatch` flags such as `--account=…` |

1. **Tokenizer** (trained on a ~15k-docs-per-domain sample):
   ```bash
   python -m femtoscience.data.pipeline sample-tokenizer --recipe configs/ablation_recipe.toml
   python -m femtoscience.data.pipeline train-tokenizers --recipe configs/ablation_recipe.toml
   # -> $FEMTOSCIENCE_DATA_DIR/tokenizers/femtoscience_65k_modal
   ```
2. **Corpus** (one CPU job per domain; ~15 min – 5 h each with 16 cores):
   ```bash
   for d in papers stem_edu math code chemistry proteins dna agentic; do
     sbatch $SBATCH_EXTRA scripts/data_job.sh python -m femtoscience.data.pipeline build-shards \
       --recipe configs/corpus_v1_recipe.toml --tokenizer $FEMTOSCIENCE_TOKENIZER \
       --out-dir $FEMTOSCIENCE_DATA_DIR/corpus_v1_modal --shard-tokens 100000000 --val-permille 5 \
       --domains $d --workers 16 --approve-large-downloads
   done
   cp -r $FEMTOSCIENCE_TOKENIZER $FEMTOSCIENCE_DATA_DIR/corpus_v1_modal/tokenizer
   ```
   Several sources exceed 50 GB; the pipeline refuses them unless `--approve-large-downloads` is set.
3. **Pretraining** (4 chained Slurm jobs, exact hyperparameters of the released run):
   ```bash
   bash scripts/pretrain_stages.sh          # STAGES="s3" to (re)submit a single stage
   ```
   Single-node local run of any stage: `bash scripts/train_job.sh <train args>` (uses `torchrun`).
4. **Evaluation**:
   ```bash
   python -m femtoscience.eval --ckpt $CKPT --data-root $FEMTOSCIENCE_DATA_ROOT --tokenizer $FEMTOSCIENCE_TOKENIZER \
     --stage ablation_2b --doc-mask --max-batches 2 --batch-size 4                # per-domain BPB
   python -m femtoscience.eval_core --ckpt $CKPT --tokenizer $FEMTOSCIENCE_TOKENIZER --out-json core.json   # CORE
   python scripts/eval_long_context.py --ckpts $S1 $S3 --tokenizer $FEMTOSCIENCE_TOKENIZER \
     --data-root $FEMTOSCIENCE_DATA_ROOT --modes window doc --out-json long_ctx.json     # position buckets
   python -m femtoscience.eval_multimodal --ckpt $CKPT --tokenizer $FEMTOSCIENCE_TOKENIZER \
     --cache-dir $FEMTOSCIENCE_EVAL_CACHE --out-json mm.json                            # scientific probes
   ```
5. **Release conversion** (CPU, ~12 GB RAM per checkpoint; drops optimizer state, writes bf16 safetensors,
   verifies HF-vs-native logit parity and bf16-vs-fp32 NLL):
   ```bash
   python -m femtoscience.convert --ckpt $FEMTOSCIENCE_RUNS/femtoscience_s3/step_0019073.pt \
     --tokenizer $FEMTOSCIENCE_TOKENIZER --out-dir out/stage3 --stage stage3_cooldown_16k \
     --cumulative-tokens 250e9 --world-size 8
   # or all four stages as one CPU Slurm job:
   FEMTOSCIENCE_RELEASE=out sbatch $SBATCH_EXTRA --export=ALL scripts/convert_release_job.sh
   ```

## Repository layout

```
configs/   models.toml (presets incl. `smoke`), data_mix.toml (stage weights), corpus / ablation recipes
src/femtoscience/
  model.py        FemtoScienceMoE: GQA + QK-Norm + G1 gate, MoE (grouped_mm on CUDA), MTP-1, doc-mask, chunked CE
  optim.py        MuonAdamW (2-D + 3-D expert Newton–Schulz, DDP-sharded), WSD / 1_minus_sqrt schedule
  tokenizer.py    modality-aware 65k tokenizer
  formatters.py   per-source record → text formatting (as used to build corpus_v1_modal)
  data/           prepare.py / pipeline.py (sharding), loader.py (multi-domain packed loader, prefetch)
  train.py        DDP pretraining loop (stage transitions, resume, SIGUSR1-safe checkpoints)
  eval.py, eval_core.py   per-domain BPB, CORE 22-task
  eval_multimodal.py      zero-shot scientific probes (protein, DMS, DNA, SMILES, ChemBench, LAB-Bench, …)
  infer.py        KV-cached decoding and lossless MTP-1 speculative decoding
  hub.py, convert.py, export_hf.py   release loading / conversion / HF remote code
  bench.py        throughput and kernel-parity micro-benchmarks
scripts/   Slurm wrappers, stage launcher, conversion job, long-context and scientific-probe evals
examples/  native and transformers generation
docs/      DATA_SOURCES.md (upstream of the local Parquet mirrors)
hf/        model card template and upload commands
tests/     CPU unit tests + an end-to-end smoke test (tokenizer → shards → 2-stage train → convert → reload)
```

```bash
uv sync --extra hf --extra data && uv run pytest -q && uv run ruff check .
```

## Limitations

- A **base** model: it continues text and is not instruction-tuned or safety-tuned. Output may be
  factually wrong, including plausible-looking but invalid molecules, sequences and citations.
- Small active size (229M): weak at multi-step arithmetic and exact symbolic manipulation; generated
  SMILES are rarely valid (RDKit validity 1.25% for span-tagged SMILES at Stage 3).
- DNA modelling is near the uniform-base entropy (≈1.8 BPB); proteins ≈1.36 BPB.
- English-centric; the corpus includes web text and model-generated reasoning traces with their biases.
- Not for clinical, diagnostic or safety-critical use, or for designing harmful biological or chemical agents.

## Credits

- **Model design and pretraining code:** the architecture, tokenizer, data recipe, training schedule and
  the pretraining code in this repository were designed and written by **Gemini 4 Neon**, an AI coding
  agent, working with Moksh Jain, who directed the project. The first commit in this repository's
  history imports that code unchanged, apart from replacing machine-specific paths with environment
  variables.
- **Release preparation:** **Claude** (Anthropic) prepared this public release: the safetensors
  conversion and native loader (`convert.py`, `hub.py`), fixes to the transformers remote code in
  `export_hf.py`, the stage launcher and conversion scripts, examples, release tests, the model card and
  this documentation.

## Citation

```bibtex
@misc{femtoscience2026,
  title  = {FemtoScience: a small open scientific Mixture-of-Experts language model},
  author = {Jain, Moksh},
  year   = {2026},
  url    = {https://github.com/MJ10/FemtoScience}
}
```
