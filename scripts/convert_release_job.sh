#!/bin/bash
# CPU Slurm job: convert the four pretraining-stage checkpoints (.pt with optimizer state) into
# bf16 safetensors release directories (see src/scigal/convert.py).
#
# Required environment:
#   SCIGAL_RUNS       directory holding scigal_1b_s1/, scigal_1b_s2a/, scigal_1b_s2b/, scigal_1b_s3/
#   SCIGAL_TOKENIZER  tokenizer directory (tokenizer.json + scigal_meta.json)
#   SCIGAL_RELEASE    output root; one sub-directory per stage is written
# Optional:
#   PYTHON            python with torch>=2.1, safetensors, tokenizers, numpy (default: python)
#   SCIGAL_SRC        path to this repo's src/ (default: <repo>/src)
#   STAGES            subset of "stage1 stage2a stage2b stage3" (default: all)
#
# Example:
#   sbatch --account=<acct> --export=ALL scripts/convert_release_job.sh
#SBATCH --job-name=scigal_convert
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -euo pipefail
: "${SCIGAL_RUNS:?set SCIGAL_RUNS}"
: "${SCIGAL_TOKENIZER:?set SCIGAL_TOKENIZER}"
: "${SCIGAL_RELEASE:?set SCIGAL_RELEASE}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="${SCIGAL_SRC:-$REPO_DIR/src}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

# stage label | run dir | final step | cumulative tokens
declare -A RUN=([stage1]=scigal_1b_s1 [stage2a]=scigal_1b_s2a [stage2b]=scigal_1b_s2b [stage3]=scigal_1b_s3)
declare -A STEP=([stage1]=0176429 [stage2a]=0028610 [stage2b]=0014305 [stage3]=0019073)
declare -A TOK=([stage1]=185e9 [stage2a]=215e9 [stage2b]=230e9 [stage3]=250e9)
declare -A LABEL=([stage1]=stage1_pretrain_4k [stage2a]=stage2a_midtrain_4k [stage2b]=stage2b_midtrain_16k [stage3]=stage3_cooldown_16k)

mkdir -p "$SCIGAL_RELEASE"
"$PYTHON" -c "import scigal, sys; print('scigal from', scigal.__file__, '| python', sys.version.split()[0])"
for s in ${STAGES:-stage1 stage2a stage2b stage3}; do
    ckpt="$SCIGAL_RUNS/${RUN[$s]}/step_${STEP[$s]}.pt"
    out="$SCIGAL_RELEASE/$s"
    echo "[$(date +%H:%M:%S)] $s: $ckpt -> $out"
    "$PYTHON" -m scigal.convert \
        --ckpt "$ckpt" --tokenizer "$SCIGAL_TOKENIZER" --out-dir "$out" \
        --stage "${LABEL[$s]}" --cumulative-tokens "${TOK[$s]}" --world-size 8 \
        | tee "$out.report.json"
done
echo "[$(date +%H:%M:%S)] done"
du -sh "$SCIGAL_RELEASE"/*
