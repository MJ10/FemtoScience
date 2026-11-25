#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#
# Base-model evaluation behind the README "Results (base model)" tables, one job on a 4-GPU node:
#   GPU 0: scientific probes on Stage 3, then CORE on Stage 3 (RUN_CORE=1)
#   GPU 1: scientific probes on Stage 1
#   GPU 2: scientific probes on Galactica-1.3B, then Galactica-125M
#   GPU 3: 16K long-context buckets on Stage 3 + Stage 1, with and without document masking
#
# Example (paths are inputs, nothing is hard-coded):
#   CKPT_S1=.../step_0176429.pt CKPT_S3=.../step_0019073.pt TOK=.../tokenizer \
#   DATA_ROOT=.../corpus_v1_modal FEMTOSCIENCE_EVAL_CACHE=.../eval_cache CORE_BUNDLE=.../eval_bundle \
#   OUT_DIR=.../evals sbatch --account=<acct> --gpus-per-node=h100:4 scripts/eval_base_job.sh
# The benchmark cache is produced by scripts/stage_eval_data.py (run on a machine with internet).

set -euo pipefail

: "${CKPT_S1:?set CKPT_S1}" "${CKPT_S3:?set CKPT_S3}" "${TOK:?set TOK (tokenizer dir)}"
: "${DATA_ROOT:?set DATA_ROOT (corpus with <domain>/val.bin)}" "${FEMTOSCIENCE_EVAL_CACHE:?set FEMTOSCIENCE_EVAL_CACHE}"
: "${OUT_DIR:?set OUT_DIR}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_CORE="${RUN_CORE:-1}"
GAL_MODELS="${GAL_MODELS:-facebook/galactica-1.3b facebook/galactica-125m}"

export PYTHONPATH="$CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HOME="${HF_HOME:-$FEMTOSCIENCE_EVAL_CACHE/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$OUT_DIR/logs"
cd "$CODE_DIR"
echo "host=$(hostname) code=$CODE_DIR out=$OUT_DIR python=$PYTHON_BIN"
"$PYTHON_BIN" -c "import torch, sys; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), sys.version.split()[0])"

mm() {  # mm <out-name> <args...>
    local name="$1"
    shift
    "$PYTHON_BIN" -m femtoscience.eval_multimodal "$@" --cache-dir "$FEMTOSCIENCE_EVAL_CACHE" \
        --out-json "$OUT_DIR/$name.json"
}

(
    export CUDA_VISIBLE_DEVICES=0
    mm mm_s3 --ckpt "$CKPT_S3" --tokenizer "$TOK"
    if [ "$RUN_CORE" = "1" ]; then
        : "${CORE_BUNDLE:?set CORE_BUNDLE or RUN_CORE=0}"
        "$PYTHON_BIN" -m femtoscience.eval_core --ckpt "$CKPT_S3" --tokenizer "$TOK" \
            --bundle-dir "$CORE_BUNDLE" --prefix-mode none --out-json "$OUT_DIR/core_s3.json"
    fi
) > "$OUT_DIR/logs/gpu0_s3_core.log" 2>&1 &
P0=$!
(
    export CUDA_VISIBLE_DEVICES=1
    mm mm_s1 --ckpt "$CKPT_S1" --tokenizer "$TOK"
) > "$OUT_DIR/logs/gpu1_s1.log" 2>&1 &
P1=$!
(
    export CUDA_VISIBLE_DEVICES=2
    for m in $GAL_MODELS; do
        mm "mm_$(basename "$m")" --hf-model "$m"
    done
) > "$OUT_DIR/logs/gpu2_galactica.log" 2>&1 &
P2=$!
(
    export CUDA_VISIBLE_DEVICES=3
    "$PYTHON_BIN" scripts/eval_long_context.py --ckpts "$CKPT_S3" "$CKPT_S1" --tokenizer "$TOK" \
        --data-root "$DATA_ROOT" --domains papers code stem_edu dna --seq-len 16384 --seqs-per-domain 8 \
        --modes window doc --out-json "$OUT_DIR/long_ctx.json"
) > "$OUT_DIR/logs/gpu3_long_ctx.log" 2>&1 &
P3=$!

FAIL=0
for p in $P0 $P1 $P2 $P3; do
    wait "$p" || FAIL=1
done
shopt -s nullglob
MM=("$OUT_DIR"/mm_*.json)
if [ "${#MM[@]}" -gt 0 ]; then
    "$PYTHON_BIN" -m femtoscience.eval_multimodal --compare "${MM[@]}" | tee "$OUT_DIR/mm_compare.md"
fi
[ "$FAIL" -eq 0 ] || { echo "[ERROR] a worker failed; see $OUT_DIR/logs" >&2; exit 1; }
echo "done -> $OUT_DIR"
