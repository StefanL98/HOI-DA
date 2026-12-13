#!/usr/bin/env bash

set -euo pipefail

export SCHEDULE="${SCHEDULE:-multistep_with_warmup}"
export LR="${LR:-1e-4}"
export LR_BACKBONE="${LR_BACKBONE:-1e-5}"
export TEXT_ENCODER_LR="${TEXT_ENCODER_LR:-5e-6}"
export FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.05}"
export LR_DROP="${LR_DROP:-32}"
export MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-16}"
export MASTER_PORT="${MASTER_PORT:-29502}"
export USE_TEXT_GUIDANCE="${USE_TEXT_GUIDANCE:-1}"
export TEXT_GUIDED_DECODER="${TEXT_GUIDED_DECODER:-1}"
export TASK_ORTH_COEF="${TASK_ORTH_COEF:--1}"
export HORIZON_ORTH_COEF="${HORIZON_ORTH_COEF:--1}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
export RESUME="${RESUME:-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train_detant_vidhoi.sh" "$@"
