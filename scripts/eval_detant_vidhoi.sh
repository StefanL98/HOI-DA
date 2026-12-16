#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_hoida_vidhoi.sh"

if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "Cannot find training script: ${TRAIN_SCRIPT}"
    exit 1
fi

# Usage:
#   bash scripts/eval_detant_vidhoi.sh /path/to/checkpoint.pth
#   bash scripts/eval_detant_vidhoi.sh /path/to/run_dir
#   CHECKPOINT=/path/to/checkpoint.pth bash scripts/eval_detant_vidhoi.sh
CHECKPOINT="${CHECKPOINT:-}"
SEED="${SEED:-21}"
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
    CHECKPOINT="$1"
    shift
fi

if [ -z "${CHECKPOINT}" ]; then
    echo "Usage: bash scripts/eval_detant_vidhoi.sh /path/to/checkpoint.pth [extra-main.py-args]"
    echo "   or: CHECKPOINT=/path/to/checkpoint.pth bash scripts/eval_detant_vidhoi.sh [extra-main.py-args]"
    exit 1
fi

if [ -d "${CHECKPOINT}" ]; then
    if [ -f "${CHECKPOINT}/checkpoint_pre_eval.pth" ]; then
        CHECKPOINT="${CHECKPOINT}/checkpoint_pre_eval.pth"
    elif [ -f "${CHECKPOINT}/checkpoint.pth" ]; then
        CHECKPOINT="${CHECKPOINT}/checkpoint.pth"
    else
        echo "No checkpoint file found in run dir: ${CHECKPOINT}"
        echo "Expected checkpoint_pre_eval.pth or checkpoint.pth"
        exit 1
    fi
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "Missing checkpoint: ${CHECKPOINT}"
    exit 1
fi

# Resolve relative paths before the training launcher changes directory.
CHECKPOINT="$(cd -- "$(dirname -- "$CHECKPOINT")" && pwd)/$(basename -- "$CHECKPOINT")"

# Profiling reports parameter counts, GFLOPs, latency, and peak memory.
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export MASTER_PORT="${MASTER_PORT:-29601}"
export EVAL_PROFILE="${EVAL_PROFILE:-1}"
if [ "${EVAL_PROFILE}" = "1" ] && [ "${NPROC_PER_NODE}" != "1" ]; then
    echo "EVAL_PROFILE=1 needs NPROC_PER_NODE=1"
    exit 1
fi

# batch_size=1 makes latency per clip (ms/clip), FPS counts frames; first 30 batches are warmup; later args override the train script's --batch_size 4.
EXTRA_ARGS=(--batch_size "${BATCH_SIZE:-1}" "$@")

echo "Evaluating checkpoint: ${CHECKPOINT}"
echo "NPROC_PER_NODE=${NPROC_PER_NODE}, MASTER_PORT=${MASTER_PORT}"

bash "${TRAIN_SCRIPT}" \
    --resume "${CHECKPOINT}" \
    --eval \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"
