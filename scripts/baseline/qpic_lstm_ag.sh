#!/usr/bin/env bash
# QPIC_LSTM cross-dataset transfer: VidHOI -> Action Genome (full fine-tune).
#
# Loads a *_LSTM checkpoint trained on VidHOI by qpic_lstm_vidhoi.sh. The QPIC image
# backbone stays permanently frozen (hard-coded in QPIC_LSTM.__init__), but
# everything else trains:
#   frozen   : QPIC backbone
#   trainable: TemporalEncoder, RecursiveForecastingHead,
#              verb_clf (256 -> 26) and backbone.obj_class_embed (256 -> 37)
#
# A linear probe (--freeze_temporal, only the classifier heads trainable) under-fits
# on AG, since the VidHOI-trained temporal dynamics do not transfer as-is — so the
# LSTM temporal encoder and forecasting head are fine-tuned here as well.
#
# Both classifier heads must be re-learned because AG has a different label space
# than VidHOI (78 obj / 50 verb -> 36 obj / 26 verb). main.py detects the *_LSTM
# checkpoint, skips the 'backbone.' prefixing, and drops the shape-mismatched heads
# automatically.
#
# Usage:
#   PRETRAINED=/path/to/vidhoi_detrhoi_lstm.pth bash scripts/baseline/qpic_lstm_ag.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Optionally activate an existing Conda environment. By default, use the
# currently active Python environment.
CONDA_ENV="${CONDA_ENV:-}"
if [ -n "${CONDA_ENV}" ]; then
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
    else
        echo "CONDA_ENV is set, but Conda could not be initialized."
        exit 1
    fi
    conda activate "${CONDA_ENV}"
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29504}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/AG}"
# Must be a QPIC_LSTM checkpoint trained on VidHOI (produced by qpic_lstm_vidhoi.sh).
PRETRAINED="${PRETRAINED:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/output/qpic_lstm_ag}"
EPOCHS="${EPOCHS:-50}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
ANTICIPATION_VERB_COEF="${ANTICIPATION_VERB_COEF:-0.8}"
ANTICIPATION_HORIZON_GAMMA="${ANTICIPATION_HORIZON_GAMMA:-0.7}"
ANTICIPATION_RAMP_EPOCHS="${ANTICIPATION_RAMP_EPOCHS:-8}"
ANTICIPATION_RAMP_START_FACTOR="${ANTICIPATION_RAMP_START_FACTOR:-0.25}"
DETECTION_FRAME_WEIGHTING="${DETECTION_FRAME_WEIGHTING:-linear}"
DETECTION_FRAME_WEIGHT_POWER="${DETECTION_FRAME_WEIGHT_POWER:-1.0}"
ANTICIPATION="${ANTICIPATION:-1}"
# TemporalEncoder + RecursiveForecastingHead + both classifier heads all train now,
# so use the same LR as training the LSTM from scratch (qpic_lstm_vidhoi.sh), not the higher
# linear-probe LR.
LR="${LR:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
# param_dicts splits on `"backbone" in name`, which would put the trainable
# backbone.obj_class_embed into the lr_backbone group. Keep them equal so it shares
# the same learning rate as the rest of the trainable parameters.
LR_BACKBONE="${LR_BACKBONE:-${LR}}"
# Set GRADIENT_STRATEGY=vanilla to disable accumulation (accum_step must be >1
# when gradient_strategy=gradient_accumulation, so ACCUM_STEP=1 alone would error).
GRADIENT_STRATEGY="${GRADIENT_STRATEGY:-gradient_accumulation}"
ACCUM_STEP="${ACCUM_STEP:-2}"
SCHEDULE="${SCHEDULE:-step}"
FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.05}"
LR_DROP="${LR_DROP:-30}"
MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-15}"
BACKBONE="${BACKBONE:-resnet50}"
MIN_FUTURE="${MIN_FUTURE:-3}"
RESUME="${RESUME:-}"

if [ ! -e "${DATA_ROOT}/images" ]; then
    echo "Expected ${DATA_ROOT}/images to exist. The AG loader reads frames from hoi_path/images/..."
    exit 1
fi

if [ ! -f "${DATA_ROOT}/AG_annotation/train_frame_hoia.json" ]; then
    echo "Missing ${DATA_ROOT}/AG_annotation/train_frame_hoia.json"
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS=("$@")

HAS_RESUME=0
if [ -n "${RESUME}" ]; then
    HAS_RESUME=1
fi
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
    if [ "${EXTRA_ARGS[$i]}" = "--resume" ]; then
        HAS_RESUME=1
        break
    fi
    if [[ "${EXTRA_ARGS[$i]}" == --resume=* ]]; then
        HAS_RESUME=1
        break
    fi
done

if [ -z "${PRETRAINED}" ] && [ "${HAS_RESUME}" -eq 0 ]; then
    echo "Set PRETRAINED for a fresh run, or provide a checkpoint with RESUME or --resume."
    exit 1
fi

if [ -n "${PRETRAINED}" ] && [ ! -f "${PRETRAINED}" ] && [ "${HAS_RESUME}" -eq 0 ]; then
    echo "Missing pretrained checkpoint: ${PRETRAINED}"
    echo "Train one first with qpic_lstm_vidhoi.sh (VidHOI), then point PRETRAINED at it."
    exit 1
fi

LAUNCH_ARGS=(
    --output_dir "${OUTPUT_ROOT}"
    --dataset_file ag
    --hoi_path "${DATA_ROOT}"
    --model_file QPIC_LSTM
    # AG has a different object vocabulary, so obj_class_embed is re-learned.
    # (--freeze_temporal deliberately omitted: TemporalEncoder and
    # RecursiveForecastingHead fine-tune too, not just the classifier heads.)
    --lstm_train_obj_clf
    --load_backbone supervised
    --num_obj_classes 36
    --num_verb_classes 26
    --backbone "${BACKBONE}"
    --set_cost_bbox 2.5
    --set_cost_giou 1
    --bbox_loss_coef 2.5
    --giou_loss_coef 1
    --num_workers 4
    --batch_size "${BATCH_SIZE}"
    --lr_drop "${LR_DROP}"
    --epochs "${EPOCHS}"
    --save_interval "${SAVE_INTERVAL}"
    --lr "${LR}"
    --lr_backbone "${LR_BACKBONE}"
    --schedule "${SCHEDULE}"
    --fraction_warmup_steps "${FRACTION_WARMUP_STEPS}"
    --multistep_interval "${MULTISTEP_INTERVAL}"
    --use_nms_filter
    --obj_loss_type cross_entropy
    --verb_loss_type focal
    --anticipation_verb_coef "${ANTICIPATION_VERB_COEF}"
    --anticipation_horizon_gamma "${ANTICIPATION_HORIZON_GAMMA}"
    --anticipation_ramp_epochs "${ANTICIPATION_RAMP_EPOCHS}"
    --anticipation_ramp_start_factor "${ANTICIPATION_RAMP_START_FACTOR}"
    --detection_frame_weighting "${DETECTION_FRAME_WEIGHTING}"
    --detection_frame_weight_power "${DETECTION_FRAME_WEIGHT_POWER}"
    # QPIC topology — must match the VidHOI *_LSTM checkpoint.
    --enc_layers 6
    --dec_layers 6
    --num_queries 100
    --hidden_dim 256
    --dim_feedforward 2048
    --sample_mode window
    --min_length 6
    --max_length 6
    --min_future "${MIN_FUTURE}"
    --val_ratio 0.4
    --resume "${RESUME}"
)

if [ -n "${PRETRAINED}" ]; then
    LAUNCH_ARGS+=(--pretrained "${PRETRAINED}")
fi

if [ "${ANTICIPATION}" = "0" ]; then
    LAUNCH_ARGS+=(--no-anticipation)
fi

if [ "${GRADIENT_STRATEGY}" = "gradient_accumulation" ]; then
    LAUNCH_ARGS+=(--gradient_strategy gradient_accumulation --accum_step "${ACCUM_STEP}")
else
    LAUNCH_ARGS+=(--gradient_strategy "${GRADIENT_STRATEGY}")
fi

"${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    main.py \
    "${LAUNCH_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
