#!/usr/bin/env bash

set -euo pipefail

export SCHEDULE="${SCHEDULE:-multistep_with_warmup}"
export LR="${LR:-1e-4}"
export LR_BACKBONE="${LR_BACKBONE:-1e-5}"
export TEXT_ENCODER_LR="${TEXT_ENCODER_LR:-5e-6}"
export FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.05}"
export LR_DROP="${LR_DROP:-30}"
export MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-14}"
export USE_TEXT_GUIDANCE="${USE_TEXT_GUIDANCE:-1}"
export TEXT_GUIDED_DECODER="${TEXT_GUIDED_DECODER:-1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export RESUME="${RESUME:-}"


SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train_detant_ag.sh" "$@"
