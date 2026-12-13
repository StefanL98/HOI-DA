#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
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
MASTER_PORT="${MASTER_PORT:-29501}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/AG}"
PRETRAINED="${PRETRAINED:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/output/ag}"
EPOCHS="${EPOCHS:-60}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
TASK_ORTH_COEF="${TASK_ORTH_COEF:-0.05}"
HORIZON_ORTH_COEF="${HORIZON_ORTH_COEF:-0.05}"
ANTICIPATION_VERB_COEF="${ANTICIPATION_VERB_COEF:-0.8}"
ANTICIPATION_HORIZON_GAMMA="${ANTICIPATION_HORIZON_GAMMA:-0.7}"
ANTICIPATION_RAMP_EPOCHS="${ANTICIPATION_RAMP_EPOCHS:-8}"
ANTICIPATION_RAMP_START_FACTOR="${ANTICIPATION_RAMP_START_FACTOR:-0.25}"
DETECTION_FRAME_WEIGHTING="${DETECTION_FRAME_WEIGHTING:-linear}"
DETECTION_FRAME_WEIGHT_POWER="${DETECTION_FRAME_WEIGHT_POWER:-1.0}"
ANTICIPATION_TEMPORAL_SUMMARY="${ANTICIPATION_TEMPORAL_SUMMARY:-1}"
TEXT_GUIDED_DECODER="${TEXT_GUIDED_DECODER:-1}"
USE_TEXT_GUIDANCE="${USE_TEXT_GUIDANCE:-1}"
TEXT_GUIDED_DECODER_SCALE="${TEXT_GUIDED_DECODER_SCALE:-1.0}"
ANTICIPATION="${ANTICIPATION:-1}"
LR="${LR:-1e-4}"
LR_BACKBONE="${LR_BACKBONE:-1e-5}"
TEXT_ENCODER_LR="${TEXT_ENCODER_LR:-1e-5}"
SCHEDULE="${SCHEDULE:-multistep_with_warmup}"
FRACTION_WARMUP_STEPS="${FRACTION_WARMUP_STEPS:-0.08}"
LR_DROP="${LR_DROP:-30}"
MULTISTEP_INTERVAL="${MULTISTEP_INTERVAL:-15}"
BACKBONE="${BACKBONE:-resnet50}"
PRETRAINED_SWIN="${PRETRAINED_SWIN:-}"
DROP_PATH_RATE="${DROP_PATH_RATE:-0.2}"
NUM_FEATURE_LEVELS="${NUM_FEATURE_LEVELS:-4}"
# `3` guarantees f1/f3 supervision; set to `7` if you want all f1/f3/f5/f7
# horizons to be available on every sampled training clip.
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

if [ ! -f "${DATA_ROOT}/AG_annotation/val_frame_hoia.json" ]; then
    echo "Missing ${DATA_ROOT}/AG_annotation/val_frame_hoia.json"
    exit 1
fi

if [ ! -f "${DATA_ROOT}/AG_annotation/meta_data.json" ]; then
    echo "Missing ${DATA_ROOT}/AG_annotation/meta_data.json"
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS=("$@")

HAS_RESUME=0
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
    echo "Set PRETRAINED=/path/to/checkpoint.pth for a fresh run, or pass --resume /path/to/checkpoint.pth."
    exit 1
fi

if [ -n "${PRETRAINED}" ] && [ ! -f "${PRETRAINED}" ] && [ "${HAS_RESUME}" -eq 0 ]; then
    echo "Missing pretrained checkpoint: ${PRETRAINED}"
    exit 1
fi

LAUNCH_ARGS=(
    --hoi
    --hoi_path "${DATA_ROOT}"
    --dataset_file ag
    --num_obj_classes 36
    --num_verb_classes 26
    --ParSe_Clip
    --backbone "${BACKBONE}"
    --load_backbone supervised
    --drop_path_rate "${DROP_PATH_RATE}"
    --num_feature_levels "${NUM_FEATURE_LEVELS}"
    --set_cost_bbox 2.5
    --set_cost_giou 1
    --bbox_loss_coef 2.5
    --giou_loss_coef 1
    --batch_size 4
    --num_workers 4
    --epochs "${EPOCHS}"
    --output_dir "${OUTPUT_ROOT}"
    --save_interval "${SAVE_INTERVAL}"
    --lr "${LR}"
    --lr_backbone "${LR_BACKBONE}"
    --text_encoder_lr "${TEXT_ENCODER_LR}"
    --schedule "${SCHEDULE}"
    --lr_drop "${LR_DROP}"
    --fraction_warmup_steps "${FRACTION_WARMUP_STEPS}"
    --multistep_interval "${MULTISTEP_INTERVAL}"
    --use_nms_filter
    --text_guided_decoder_scale "${TEXT_GUIDED_DECODER_SCALE}"
    --obj_loss_type cross_entropy
    --verb_loss_type focal
    --anticipation_verb_coef "${ANTICIPATION_VERB_COEF}"
    --anticipation_horizon_gamma "${ANTICIPATION_HORIZON_GAMMA}"
    --anticipation_ramp_epochs "${ANTICIPATION_RAMP_EPOCHS}"
    --anticipation_ramp_start_factor "${ANTICIPATION_RAMP_START_FACTOR}"
    --detection_frame_weighting "${DETECTION_FRAME_WEIGHTING}"
    --detection_frame_weight_power "${DETECTION_FRAME_WEIGHT_POWER}"
    --dec_layers 3
    --enc_layers 6
    --num_queries 180
    --hidden_dim 256
    --giou_verb_label
    --sample_mode window
    --min_length 6
    --max_length 6
    --min_future "${MIN_FUTURE}"
    --use_horizon_query_embedding
    --task_orth_coef "${TASK_ORTH_COEF}"
    --horizon_orth_coef "${HORIZON_ORTH_COEF}"
    --use_no_obj_token
    --resume "${RESUME}"
)

if [ -n "${PRETRAINED}" ]; then
    LAUNCH_ARGS+=(--pretrained "${PRETRAINED}")
fi

if [ -n "${PRETRAINED_SWIN}" ]; then
    LAUNCH_ARGS+=(--pretrained_swin "${PRETRAINED_SWIN}")
fi

if [ "${ANTICIPATION}" = "0" ]; then
    LAUNCH_ARGS+=(--no-anticipation)
fi

if [ "${ANTICIPATION_TEMPORAL_SUMMARY}" = "0" ]; then
    LAUNCH_ARGS+=(--no-anticipation_temporal_summary)
fi

if [ "${TEXT_GUIDED_DECODER}" = "0" ]; then
    LAUNCH_ARGS+=(--no-text_guided_decoder)
fi
if [ "${USE_TEXT_GUIDANCE}" = "1" ]; then
    LAUNCH_ARGS+=(--use_text_verb_prior)
fi

"${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    main.py \
    "${LAUNCH_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
