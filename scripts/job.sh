#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00

set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
export PYTHONUNBUFFERED=1

VENV_TAR="${FEMTOSCIENCE_VENV_TAR:-}"  # optional tarred venv, unpacked into $SLURM_TMPDIR
LOCAL_VENV=""
cleanup_venv() {
    if [ -n "$LOCAL_VENV" ] && [ -d "$LOCAL_VENV" ]; then
        rm -rf "$LOCAL_VENV"
    fi
}
trap cleanup_venv EXIT

if [ -n "${SLURM_TMPDIR:-}" ] && [ -f "$VENV_TAR" ]; then
    LOCAL_VENV="$SLURM_TMPDIR/venv_${SLURM_JOB_ID:-$$}"
    mkdir -p "$LOCAL_VENV"
    tar -xf "$VENV_TAR" -C "$LOCAL_VENV"
    export VIRTUAL_ENV="$LOCAL_VENV"
    export PATH="$LOCAL_VENV/bin:$PATH"
elif [ -d "$PWD/.venv/bin" ]; then
    export VIRTUAL_ENV="$PWD/.venv"
    export PATH="$PWD/.venv/bin:$PATH"
fi

echo "Running command (venv=${VIRTUAL_ENV:-uv}): $*"
if [ -n "${VIRTUAL_ENV:-}" ]; then
    srun "$@"
else
    srun uv run --no-sync "$@"
fi
