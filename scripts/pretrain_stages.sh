#!/bin/bash
# Submit the full 250B-token FemtoScience pretraining recipe as a chain of Slurm jobs.
#
#   Stage 1   185B tokens @ 4K   WSD warmup 2000 -> flat               176,429 steps
#   Stage 2a   30B tokens @ 4K   midtrain mix, flat LR                  28,610 steps
#   Stage 2b   15B tokens @ 16K  midtrain mix, doc-mask, 200 warmup     14,305 steps
#   Stage 3    20B tokens @ 16K  anneal mix, doc-mask, frozen MoE bias,
#                                1_minus_sqrt decay 1.0 -> 0.0          19,073 steps
#
# Every stage uses 1,048,576 tokens/step on 8 GPUs (B*GA*T*8): 16*2*4096 at 4K, 4*2*16384 at 16K.
# Each stage restarts its step counter (--reset-step) and initialises from the previous stage's
# final checkpoint, keeping optimizer state. Re-submitting a stage resumes from its latest.pt.
#
# Required environment:
#   FEMTOSCIENCE_DATA_ROOT  corpus directory with one sub-directory of uint16 shards per domain
#   FEMTOSCIENCE_TOKENIZER  tokenizer directory
#   FEMTOSCIENCE_RUNS       output root for run directories
# Optional:
#   SBATCH_EXTRA      extra sbatch flags, e.g. "--account=<acct> --partition=<p>"
#   GPUS              GPUs per node (default 8; tokens/step scales with it)
#   STAGES            subset of "s1 s2a s2b s3" (default all, chained with afterok)
#   S1_TIME ...       per-stage wall time (defaults below are for 8x H200)
#   WANDB             set to 1 to log to Weights & Biases (offline mode by default)
#
# Usage:  bash scripts/pretrain_stages.sh

set -euo pipefail
: "${FEMTOSCIENCE_DATA_ROOT:?set FEMTOSCIENCE_DATA_ROOT}"
: "${FEMTOSCIENCE_TOKENIZER:?set FEMTOSCIENCE_TOKENIZER}"
: "${FEMTOSCIENCE_RUNS:?set FEMTOSCIENCE_RUNS}"
GPUS="${GPUS:-8}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

COMMON=(
    --model-config configs/models.toml --model-preset femtoscience_1b_moe
    --data-config configs/data_mix.toml --eval-stage ablation_2b
    --data-root "$FEMTOSCIENCE_DATA_ROOT" --tokenizer "$FEMTOSCIENCE_TOKENIZER"
    --lr 6e-4 --muon-lr 1.2e-3 --weight-decay 0.1 --optimizer muon_adamw
    --decay-type 1_minus_sqrt --eval-interval 2000 --latest-interval 1000 --log-interval 50
    --compile --resume auto
)
if [ "${WANDB:-0}" = "1" ]; then COMMON+=(--wandb --wandb-project femtoscience-1b); fi

submit() {  # submit <name> <time> <dependency-or-empty> <train args...>
    local name="$1" time="$2" dep="$3"
    shift 3
    local dep_flag=()
    if [ -n "$dep" ]; then dep_flag=(--dependency="afterok:$dep"); fi
    # shellcheck disable=SC2086
    sbatch --parsable --job-name="$name" --nodes=1 --gpus-per-node="$GPUS" --cpus-per-task=32 \
        --mem=128G --time="$time" --export=ALL ${SBATCH_EXTRA:-} "${dep_flag[@]}" \
        scripts/train_job.sh "${COMMON[@]}" --run-name "$name" "$@"
}

prev=""
for st in ${STAGES:-s1 s2a s2b s3}; do
    case "$st" in
        s1)
            prev=$(submit femtoscience_s1 "${S1_TIME:-24:00:00}" "$prev" \
                --stage stage1_pretrain --run-dir "$FEMTOSCIENCE_RUNS/femtoscience_s1" \
                --max-steps 176429 --warmup-steps 2000 --decay-steps 0 \
                --batch-size 16 --grad-accum 2 --eval-batches 4 --save-interval 25000 --seed 42) ;;
        s2a)
            prev=$(submit femtoscience_s2a "${S2A_TIME:-10:00:00}" "$prev" \
                --stage stage2_midtrain --run-dir "$FEMTOSCIENCE_RUNS/femtoscience_s2a" \
                --init-from "$FEMTOSCIENCE_RUNS/femtoscience_s1/step_0176429.pt" --reset-step --seq-len 4096 \
                --max-steps 28610 --warmup-steps 0 --decay-steps 0 \
                --batch-size 16 --grad-accum 2 --eval-batches 4 --save-interval 14305 --seed 142) ;;
        s2b)
            prev=$(submit femtoscience_s2b "${S2B_TIME:-8:00:00}" "$prev" \
                --stage stage2_midtrain --run-dir "$FEMTOSCIENCE_RUNS/femtoscience_s2b" \
                --init-from "$FEMTOSCIENCE_RUNS/femtoscience_s2a/step_0028610.pt" --reset-step --seq-len 16384 --doc-mask \
                --max-steps 14305 --warmup-steps 200 --decay-steps 0 \
                --batch-size 4 --grad-accum 2 --eval-batches 2 --save-interval 7152 --seed 242) ;;
        s3)
            prev=$(submit femtoscience_s3 "${S3_TIME:-10:00:00}" "$prev" \
                --stage stage3_anneal --run-dir "$FEMTOSCIENCE_RUNS/femtoscience_s3" \
                --init-from "$FEMTOSCIENCE_RUNS/femtoscience_s2b/step_0014305.pt" --reset-step --seq-len 16384 --doc-mask \
                --moe-bias-lr 0.0 --max-steps 19073 --warmup-steps 0 --decay-steps 19073 \
                --batch-size 4 --grad-accum 2 --eval-batches 2 --save-interval 9536 --seed 342) ;;
        *) echo "unknown stage $st" >&2; exit 1 ;;
    esac
    echo "submitted $st as job $prev"
done
