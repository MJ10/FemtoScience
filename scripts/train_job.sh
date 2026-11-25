#!/bin/bash
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@120

set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_IB_DISABLE=0
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NNODES="${SLURM_NNODES:-1}"
VENV_TAR="${FEMTOSCIENCE_VENV_TAR:-}"  # optional tarred venv, unpacked into $SLURM_TMPDIR
LOCAL_VENV=""
CHILD_PID=""
cleanup_venv() {
    if [ -n "$LOCAL_VENV" ] && [ -d "$LOCAL_VENV" ]; then
        rm -rf "$LOCAL_VENV"
    fi
}
forward_usr1() {
    echo "[$(date +%Y-%m-%dT%H:%M:%S)] Caught SIGUSR1; forwarding to femtoscience.train workers..." >&2
    local sent=0
    if [ -n "$CHILD_PID" ]; then
        local queue=("$CHILD_PID")
        local idx=0
        while [ "$idx" -lt "${#queue[@]}" ]; do
            local p="${queue[$idx]}"
            idx=$((idx + 1))
            local kids
            kids=$(pgrep -P "$p" 2>/dev/null || true)
            for c in $kids; do
                queue+=("$c")
                if [ -r "/proc/$c/cmdline" ]; then
                    local cmd
                    cmd=$(tr '\0' ' ' < "/proc/$c/cmdline" 2>/dev/null || true)
                    if [[ "$cmd" == *femtoscience.train* ]] && [[ "$cmd" != *torch.distributed.run* ]] && [[ "$cmd" != *torchrun* ]]; then
                        kill -USR1 "$c" 2>/dev/null || true
                        sent=$((sent + 1))
                    fi
                fi
            done
        done
        if [ "$sent" -eq 0 ]; then
            kill -USR1 "$CHILD_PID" 2>/dev/null || true
        fi
    fi
    echo "[$(date +%Y-%m-%dT%H:%M:%S)] Sent SIGUSR1 to $sent local femtoscience.train worker(s) (CHILD_PID=${CHILD_PID:-none})" >&2
}
trap cleanup_venv EXIT
trap forward_usr1 USR1

if [ "$NNODES" -eq 1 ] && [ -n "${SLURM_TMPDIR:-}" ] && [ -f "$VENV_TAR" ]; then
    LOCAL_VENV="$SLURM_TMPDIR/venv_${SLURM_JOB_ID:-$$}"
    mkdir -p "$LOCAL_VENV"
    tar -xf "$VENV_TAR" -C "$LOCAL_VENV"
    export VIRTUAL_ENV="$LOCAL_VENV"
    export PATH="$LOCAL_VENV/bin:$PATH"
    PYTHON_BIN="$LOCAL_VENV/bin/python"
elif [ -d "$PWD/.venv/bin" ]; then
    export VIRTUAL_ENV="$PWD/.venv"
    export PATH="$PWD/.venv/bin:$PATH"
    PYTHON_BIN="$PWD/.venv/bin/python"
else
    PYTHON_BIN=""
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NGPUS=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')
elif command -v nvidia-smi >/dev/null 2>&1; then
    NGPUS=$(nvidia-smi -L | wc -l)
else
    NGPUS=1
fi
NGPUS="${NGPUS:-1}"

echo "Launching DDP training on $(hostname) with NNODES=$NNODES NGPUS=$NGPUS (venv=${VIRTUAL_ENV:-uv}) | args: $*"
if [ "$NNODES" -gt 1 ]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    MASTER_PORT="${MASTER_PORT:-$((29500 + (${SLURM_JOB_ID:-0} % 1000)))}"
    if [ -n "$PYTHON_BIN" ]; then
        srun --ntasks="$NNODES" --ntasks-per-node=1 "$PYTHON_BIN" -m torch.distributed.run \
            --nnodes="$NNODES" --nproc_per_node="$NGPUS" \
            --rdzv_id="${SLURM_JOB_ID:-femtoscience}" --rdzv_backend=c10d \
            --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
            -m femtoscience.train "$@" &
        CHILD_PID=$!
    else
        srun --ntasks="$NNODES" --ntasks-per-node=1 uv run --no-sync torchrun \
            --nnodes="$NNODES" --nproc_per_node="$NGPUS" \
            --rdzv_id="${SLURM_JOB_ID:-femtoscience}" --rdzv_backend=c10d \
            --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
            -m femtoscience.train "$@" &
        CHILD_PID=$!
    fi
elif [ -n "$PYTHON_BIN" ]; then
    "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" -m femtoscience.train "$@" &
    CHILD_PID=$!
else
    uv run --no-sync torchrun --standalone --nproc_per_node="$NGPUS" -m femtoscience.train "$@" &
    CHILD_PID=$!
fi

RC=0
while true; do
    set +e
    wait "$CHILD_PID"
    RC=$?
    set -e
    if kill -0 "$CHILD_PID" 2>/dev/null; then
        continue
    fi
    break
done
exit "$RC"
