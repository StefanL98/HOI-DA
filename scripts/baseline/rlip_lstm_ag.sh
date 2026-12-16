#!/usr/bin/env bash
# RLIP_ParSeDA_LSTM cross-dataset transfer: VidHOI -> Action Genome (full fine-tune).
#
# Loads a *_LSTM checkpoint trained on VidHOI by rlip_lstm_lstm.sh. The
# RLIP_ParSeDA backbone stays permanently frozen (hard-coded in
# RLIP_ParSeDA_LSTM.__init__), but everything else trains:
#   frozen   : RLIP_ParSeDA backbone
#   trainable: TemporalEncoder, RecursiveForecastingHead, verb_clf (256 -> 26)
#
# A linear probe (--freeze_temporal, only verb_clf trainable) under-fits on AG,
# since the VidHOI-trained temporal dynamics do not transfer as-is — so the LSTM
# temporal encoder and forecasting head are fine-tuned here as well.
#
# No object head is needed: RLIP classifies objects cross-modally (vis-text einsum),
# so the 78 -> 36 vocabulary change is absorbed by the text prompts with zero new
# parameters. main.py detects the *_LSTM checkpoint, skips the 'backbone.' prefixing,
# and drops the shape-mismatched verb_clf automatically.
#
# Usage:
#   PRETRAINED=/path/to/vidhoi_rlip_lstm.pth bash scripts/baseline/rlip_lstm_ag.sh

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

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29505}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/AG}"
# Must be an RLIP_ParSeDA_LSTM checkpoint trained on VidHOI (rlip_lstm_lstm.sh).
PRETRAINED="${PRETRAINED:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/output/rlip_lstm_ag}"
EPOCHS="${EPOCHS:-50}"
SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
ANTICIPATION_VERB_COEF="${ANTICIPATION_VERB_COEF:-0.8}"
ANTICIPATION_HORIZON_GAMMA="${ANTICIPATION_HORIZON_GAMMA:-0.7}"
ANTICIPATION_RAMP_EPOCHS="${ANTICIPATION_RAMP_EPOCHS:-8}"
ANTICIPATION_RAMP_START_FACTOR="${ANTICIPATION_RAMP_START_FACTOR:-0.25}"
DETECTION_FRAME_WEIGHTING="${DETECTION_FRAME_WEIGHTING:-linear}"
DETECTION_FRAME_WEIGHT_POWER="${DETECTION_FRAME_WEIGHT_POWER:-1.0}"
ANTICIPATION="${ANTICIPATION:-1}"
# TemporalEncoder + RecursiveForecastingHead + verb_clf all train now, so use the
# same LR as training the LSTM from scratch (rlip_lstm_lstm.sh).
LR="${LR:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR_BACKBONE="${LR_BACKBONE:-${LR}}"          # no-op: every backbone param is frozen
TEXT_ENCODER_LR="${TEXT_ENCODER_LR:-${LR}}"  # no-op: text encoder sits inside the frozen backbone
# Update the parameters once every 4 micro-batches to increase the effective batch size.
GRADIENT_STRATEGY="${GRADIENT_STRATEGY:-gradient_accumulation}"
ACCUM_STEP="${ACCUM_STEP:-4}"
SCHEDULE="${SCHEDULE:-step}"
FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.05}"
LR_DROP="${LR_DROP:-30}"
MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-15}"
BACKBONE="${BACKBONE:-resnet50}"
DROP_PATH_RATE="${DROP_PATH_RATE:-0.2}"
NUM_FEATURE_LEVELS="${NUM_FEATURE_LEVELS:-4}"
MIN_FUTURE="${MIN_FUTURE:-3}"
RESUME="${RESUME:-}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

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
    echo "Train one first with rlip_lstm_lstm.sh (VidHOI), then point PRETRAINED at it."
    exit 1
fi

LAUNCH_ARGS=(
    --output_dir "${OUTPUT_ROOT}"
    --dataset_file ag
    --hoi_path "${DATA_ROOT}"
    --model_file RLIP_ParSeDA_LSTM
    # (--freeze_temporal deliberately omitted: TemporalEncoder and
    # RecursiveForecastingHead fine-tune too, not just verb_clf.)
    --load_backbone supervised
    --num_obj_classes 36
    --num_verb_classes 26
    --backbone "${BACKBONE}"
    --drop_path_rate "${DROP_PATH_RATE}"
    --num_feature_levels "${NUM_FEATURE_LEVELS}"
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
    --text_encoder_lr "${TEXT_ENCODER_LR}"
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
    # RLIP_ParSeDA topology — must match the VidHOI *_LSTM checkpoint.
    --enc_layers 6
    --dec_layers 3
    --num_queries 128
    --dim_feedforward 2048
    --dropout 0.0
    --with_box_refine
    --use_no_obj_token
    --fusion_type GLIP_attn
    --gating_mechanism VXAc
    --verb_query_tgt_type vanilla_MBF
    --fusion_interval 2
    --fusion_last_vis
    --lang_aux_loss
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
