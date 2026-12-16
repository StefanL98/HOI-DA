#!/usr/bin/env bash
# Training script for RLIP_ParSeDA_ADAPT — naive video HOI baseline.
#
# Backbone: frozen RLIP_ParSeDA image-HOI model (loaded from PRETRAINED).
# Trainable: TemporalEncoder (2-layer LSTM) + RecursiveForecastingHead + verb_clf.
# Loss: verb focal loss only (present clip + horizons 1/3/5/7).
#
# Usage:
#   PRETRAINED=/path/to/rlip_parseda_checkpoint.pth bash scripts/baseline/rlip_lstm_lstm.sh
#   NPROC_PER_NODE=4 PRETRAINED=... bash scripts/baseline/rlip_lstm_lstm.sh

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

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29502}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/VidHOI}"
# Must be a pretrained RLIP_ParSeDA checkpoint (image HOI, e.g. trained on HICO-DET).
# main.py automatically adds the 'backbone.' key prefix when --model_file RLIP_ParSeDA_LSTM is set.
PRETRAINED="${PRETRAINED:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/output/rlip_lstm_vidhoi}"
EPOCHS="${EPOCHS:-50}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
ANTICIPATION_VERB_COEF="${ANTICIPATION_VERB_COEF:-0.8}"
ANTICIPATION_HORIZON_GAMMA="${ANTICIPATION_HORIZON_GAMMA:-0.7}"
ANTICIPATION_RAMP_EPOCHS="${ANTICIPATION_RAMP_EPOCHS:-8}"
ANTICIPATION_RAMP_START_FACTOR="${ANTICIPATION_RAMP_START_FACTOR:-0.25}"
DETECTION_FRAME_WEIGHTING="${DETECTION_FRAME_WEIGHTING:-linear}"
DETECTION_FRAME_WEIGHT_POWER="${DETECTION_FRAME_WEIGHT_POWER:-1.0}"
ANTICIPATION="${ANTICIPATION:-1}"
# Higher LR is appropriate: only TemporalEncoder + RecursiveForecastingHead + verb_clf train.
LR="${LR:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR_BACKBONE="${LR_BACKBONE:-1e-5}"      # no-op: backbone params have requires_grad=False
TEXT_ENCODER_LR="${TEXT_ENCODER_LR:-1e-5}"  # no-op: text encoder is inside frozen backbone
SCHEDULE="${SCHEDULE:-step}"
FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.05}"
LR_DROP="${LR_DROP:-30}"
MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-15}"
BACKBONE="${BACKBONE:-resnet50}"
DROP_PATH_RATE="${DROP_PATH_RATE:-0.2}"
NUM_FEATURE_LEVELS="${NUM_FEATURE_LEVELS:-4}"
# `3` guarantees f1/f3 supervision; set to `7` for all f1/f3/f5/f7 on every clip.
MIN_FUTURE="${MIN_FUTURE:-3}"
RESUME="${RESUME:-}"
# Set to 0 (e.g. by the eval script) to drop the per-layer language features kept for the aux loss.
LANG_AUX_LOSS="${LANG_AUX_LOSS:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

if [ ! -e "${DATA_ROOT}/images" ]; then
    echo "Expected ${DATA_ROOT}/images to exist. Current VidHOI loader reads frames from hoi_path/images/..."
    exit 1
fi

if [ ! -f "${DATA_ROOT}/VidHOI_annotation/train_frame_hoia.json" ]; then
    echo "Missing ${DATA_ROOT}/VidHOI_annotation/train_frame_hoia.json"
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
    exit 1
fi

LAUNCH_ARGS=(
    --output_dir "${OUTPUT_ROOT}"
    --dataset_file vidhoi
    --hoi_path "${DATA_ROOT}"
    --model_file RLIP_ParSeDA_LSTM
    --load_backbone supervised
    --num_obj_classes 78
    --num_verb_classes 50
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
    --enc_layers 6
    --dec_layers 3
    # num_queries must match the pretrained RLIP_ParSeDA checkpoint (P = num_queries // 2 pairs/frame).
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

if [ "${LANG_AUX_LOSS}" = "1" ]; then
    LAUNCH_ARGS+=(--lang_aux_loss)
fi

"${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    main.py \
    "${LAUNCH_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
