#!/bin/bash
# CPU Slurm job: convert the four pretraining-stage checkpoints (.pt with optimizer state) into
# bf16 safetensors release directories (see src/femtoscience/convert.py).
#
# Required environment:
#   FEMTOSCIENCE_RUNS       directory holding femtoscience_s1/, femtoscience_s2a/, femtoscience_s2b/, femtoscience_s3/
#   FEMTOSCIENCE_TOKENIZER  tokenizer directory (tokenizer.json + femtoscience_meta.json)
#   FEMTOSCIENCE_RELEASE    output root; one sub-directory per stage is written
# Optional:
#   PYTHON            python with torch>=2.1, safetensors, tokenizers, numpy (default: python)
#   FEMTOSCIENCE_SRC        path to this repo's src/ (default: <repo>/src)
#   RUN_PREFIX        run-dir prefix (default: femtoscience -> femtoscience_s1, ...)
#   STAGES            subset of "stage1 stage2a stage2b stage3" (default: all)
#
# Example:
#   sbatch --account=<acct> --export=ALL scripts/convert_release_job.sh
#SBATCH --job-name=femtoscience_convert
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -euo pipefail
: "${FEMTOSCIENCE_RUNS:?set FEMTOSCIENCE_RUNS}"
: "${FEMTOSCIENCE_TOKENIZER:?set FEMTOSCIENCE_TOKENIZER}"
: "${FEMTOSCIENCE_RELEASE:?set FEMTOSCIENCE_RELEASE}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="${FEMTOSCIENCE_SRC:-$REPO_DIR/src}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

# stage label | run dir | final step | cumulative tokens
RUN_PREFIX="${RUN_PREFIX:-femtoscience}"  # run dirs are ${RUN_PREFIX}_s1 ... _s3 (as written by pretrain_stages.sh)
declare -A RUN=([stage1]=${RUN_PREFIX}_s1 [stage2a]=${RUN_PREFIX}_s2a [stage2b]=${RUN_PREFIX}_s2b [stage3]=${RUN_PREFIX}_s3)
declare -A STEP=([stage1]=0176429 [stage2a]=0028610 [stage2b]=0014305 [stage3]=0019073)
declare -A TOK=([stage1]=185e9 [stage2a]=215e9 [stage2b]=230e9 [stage3]=250e9)
declare -A LABEL=([stage1]=stage1_pretrain_4k [stage2a]=stage2a_midtrain_4k [stage2b]=stage2b_midtrain_16k [stage3]=stage3_cooldown_16k)

mkdir -p "$FEMTOSCIENCE_RELEASE"
"$PYTHON" -c "import femtoscience, sys; print('femtoscience from', femtoscience.__file__, '| python', sys.version.split()[0])"
for s in ${STAGES:-stage1 stage2a stage2b stage3}; do
    ckpt="$FEMTOSCIENCE_RUNS/${RUN[$s]}/step_${STEP[$s]}.pt"
    out="$FEMTOSCIENCE_RELEASE/$s"
    echo "[$(date +%H:%M:%S)] $s: $ckpt -> $out"
    "$PYTHON" -m femtoscience.convert \
        --ckpt "$ckpt" --tokenizer "$FEMTOSCIENCE_TOKENIZER" --out-dir "$out" \
        --stage "${LABEL[$s]}" --cumulative-tokens "${TOK[$s]}" --world-size 8 \
        | tee "$out.report.json"
done
echo "[$(date +%H:%M:%S)] done"
du -sh "$FEMTOSCIENCE_RELEASE"/*
