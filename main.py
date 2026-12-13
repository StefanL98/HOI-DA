# ------------------------------------------------------------------------
# RLIPv2: Fast Scaling of Relational Language-Image Pre-training
# Copyright (c) Alibaba Group. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copyright (c) Hitachi, Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------
import argparse
import datetime
import json
import random
import time
import copy
from pathlib import Path

import numpy as np
import torch
torch.autograd.set_detect_anomaly(True)
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

import datasets
import util.misc as utils
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch, evaluate_hoi, evaluate_hoi_with_text, evaluate_hoi_with_text_matching_uniformity, \
        evaluate_sgg_with_text
from models import build_model
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# torch.autograd.set_detect_anomaly(True)

def model_uses_text_inputs(model):
    if hasattr(model, "supports_text_inputs"):
        return bool(model.supports_text_inputs)
    transformer = getattr(model, "transformer", None)
    return hasattr(model, "text_encoder") or hasattr(transformer, "text_encoder")


def model_has_text_encoder(model):
    transformer = getattr(model, "transformer", None)
    return hasattr(model, "text_encoder") or hasattr(transformer, "text_encoder")


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--text_encoder_lr', default=5e-5, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--batch_size_total', default=8, type=int, help="Total batch size for gradient accumulation.")
    parser.add_argument('--batch_size_effective', type=int, help="Effective batch size for multi-GPU training.")
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--lr_drop', default=51, type=int)
    parser.add_argument('--save_interval', default=5, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')
    parser.add_argument(
        "--schedule",
        default=None,
        type=str,
        choices=(
            "step",
            "multistep",
            "multistep_with_warmup",
            "linear_with_warmup",
            "all_linear_with_warmup",
            "multistep_with_warmup_text_linear",
        ),
    )
    parser.add_argument(
        "--multistep_interval",
        default=50,
        type=int,
        help="Epoch interval between two MultiStepLR drops.",
    )
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.9998)
    parser.add_argument("--fraction_warmup_steps", default=0.01, type=float, help="Fraction of total number of steps")
    parser.add_argument('--use_checkpoint', action='store_true') # This is for Swin-transformer to save memory.

    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")
    parser.add_argument('--frozen_vision', action = 'store_true',
                        help='Freeze vision model.')
    parser.add_argument('--unfrozen_params', action = 'store_true',
                        help='Unfreeze partial parameters.')
    parser.add_argument('--frozen_detection', action = 'store_true',
                        help='Freeze object detection part for RLIP.')


    # * Backbone
    parser.add_argument('--backbone', default='resnet50', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--load_backbone', default='supervised', type=str, choices=['swav', 'supervised'])

    # * Transformer
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=100, type=int,
                        help="Number of query slots")
    parser.add_argument('--pre_norm', action='store_true') # False
    parser.add_argument('--stochastic_context_transformer', action = 'store_true',
                        help='Enable the stochastic context transformer')
    parser.add_argument('--semantic_hidden_dim', default=256, type=int,
                        help="Size of the embeddings for semantic reasoning")
    parser.add_argument('--gru_hidden_dim', default=256, type=int,
                        help="Size of the embeddings GRU")
    parser.add_argument('--dec_layers_hopd', default=3, type=int,
                        help="For CDNHOI: Number of hopd decoding layers in the transformer")
    parser.add_argument('--dec_layers_interaction', default=3, type=int,
                        help="For CDNHOI: Number of interaction decoding layers in the transformer")

    # * Segmentation
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")


    # HOI
    # Only one of --coco, --hoi and --cross_modal_pretrain can be True.
    parser.add_argument('--hoi', action='store_true',
                        help="Train for HOI if the flag is provided")
    parser.add_argument('--sgg', action='store_true',
                        help="Train for HOI if the flag is provided")
    parser.add_argument('--coco', action='store_true',
                        help="Train for COCO if the flag is provided")
    parser.add_argument('--num_obj_classes', type=int, default=80,
                        help="Number of object classes")
    parser.add_argument('--num_verb_classes', type=int, default=117,
                        help="Number of verb classes")
    parser.add_argument('--pretrained', type=str, default='',
                        help='Pretrained model path')
    parser.add_argument('--pretrained_swin', type=str, default='',
                        help='Pretrained model path for the swin backbone only!!!')
    parser.add_argument('--drop_path_rate', default=0.2, type=float,
                        help="drop_path_rate applied in the Swin transformer.")
    parser.add_argument('--subject_category_id', default=0, type=int)
    parser.add_argument('--use_correct_subject_category_hico', action = 'store_true', 
                        help='We use the correct subject category. \
                              Previously, in HICOdetection class, the default subject category is set to 1. \
                              It is actually 0 (subject_category_id).')
    parser.add_argument('--verb_loss_type', type=str, default='focal',
                        help='Loss type for the verb classification')
    parser.add_argument('--obj_loss_type', type=str, default='cross_entropy',
                        help='Loss type for the obj (sub) classification')
    parser.add_argument('--matching_symmetric', action = 'store_true',
                        help='Whether to use symmetric cross-modal matching loss')
    parser.add_argument('--HOICVAE', action = 'store_true',
                        help='Enable the CVAE model for DETRHOI')
    parser.add_argument('--SemanticDETRHOI', action = 'store_true',
                        help='Enable the Semantic model for DETRHOI')
    parser.add_argument('--IterativeDETRHOI', action = 'store_true',
                        help='Enable the Iterative Refining model for DETRHOI')
    parser.add_argument('--DETRHOIhm', action = 'store_true',
                        help='Enable the verb heatmap query prediction for DETRHOI')
    parser.add_argument('--DETRHOI', action = 'store_true',
                        help='Enable the verb heatmap query prediction for DETRHOI')
    parser.add_argument('--OCN', action = 'store_true',
                        help='Augment DETRHOI with Cross-Modal Calibrated Semantics.')
    parser.add_argument('--SeqDETRHOI', action = 'store_true',
                        help='Sequential decoding by DETRHOI')
    parser.add_argument('--SepDETRHOI', action = 'store_true',
                        help='SepDETRHOI: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--ParSe', action = 'store_true',
                        help='ParSe: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--ParSe_Clip', action = 'store_true',
                        help='ParSe: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--ParSeD_Clip', action = 'store_true',
                        help='ParSe: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--DETRHOI_Clip', action = 'store_true',
                        help='ParSe: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--DDETRHOI_Clip', action = 'store_true',
                        help='ParSe: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--SepDETRHOIv3', action = 'store_true',
                        help='SepDETRHOIv3: Fully disentangled decoding by DETRHOI')
    parser.add_argument('--CDNHOI', action = 'store_true',
                        help='CDNHOI')
    parser.add_argument('--RLIP_ParSe', action = 'store_true',
                        help='Parallel Detection and Sequential Relation Inferring.')
    parser.add_argument('--RLIP_ParSe_Clip', action = 'store_true',
                        help='Parallel Detection and Sequential Relation Inferring.')
    parser.add_argument('--RLIP_ParSe_Clip_v2', action = 'store_true',
                        help='Parallel Detection and Sequential Relation Inferring.')
    parser.add_argument('--RLIP_ParSeD_v2', action = 'store_true',
                        help='RLIP_ParSeD_v2.')
    parser.add_argument('--RLIP_ParSeD_Clip_v2', action = 'store_true',
                        help='RLIP_ParSeD_Clip_v2.')
    parser.add_argument('--RLIP_ParSeDA_v2', action = 'store_true',
                        help='RLIP_ParSeDA_v2.') 
    parser.add_argument('--RLIP_ParSe_v2', action = 'store_true',
                        help='RLIP_ParSe_v2.') 
    parser.add_argument('--ParSeDABDDETR', action = 'store_true',
                        help='Parallel Detection and Sequential Relation Inferring using DAB-Deformable DETR.')
    parser.add_argument('--ParSeDABDETR', action = 'store_true',
                        help='Parallel Detection and Sequential Relation Inferring using DAB-DETR.')
    parser.add_argument('--RLIPParSeDABDETR', action = 'store_true',
                        help='RLIP-Parallel Detection and Sequential Relation Inferring using DAB-DETR.')
    parser.add_argument('RLIP_ParSeD_Clip', action = 'store_true',
                        help='RLIP-Parallel Detection and Sequential Relation Inferring using DAB-DETR.') 
    # DDETRHOI
    parser.add_argument('--DDETRHOI', action = 'store_true',
                        help='Deformable DETR for HOI detection.')
    parser.add_argument('--ParSeD', action = 'store_true',
                        help='ParSeD: Fully disentangled decoding by DDETRHOI.')
    parser.add_argument('--RLIP_ParSeD', action = 'store_true',
                        help='Cross-modal Parallel Detection and Sequential Relation Inferring using DDETR.')
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--two_stage', default=False, action='store_true')
    parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)

    ## DABDETR
    parser.add_argument('--transformer_activation', default='prelu', type=str)
    parser.add_argument('--num_patterns', default=0, type=int,
                        help='number of pattern embeddings. See Anchor DETR for more details.')
    parser.add_argument('--random_refpoints_xy', action='store_true', 
                        help="Random init the x,y of anchor boxes and freeze them.")
    parser.add_argument('--pe_temperatureH', default=20, type=int, 
                        help="Temperature for height positional encoding.")
    parser.add_argument('--pe_temperatureW', default=20, type=int, 
                        help="Temperature for width positional encoding.")

    # Cross-Modal Fusion
    parser.add_argument('--use_checkpoint_fusion', default=False, action='store_true', help = 'Use checkpoint to save memory.')
    parser.add_argument('--fusion_type', default = "no_fusion", choices = ("MDETR_attn", "GLIP_attn", "no_fusion"), )
    parser.add_argument('--fusion_interval', default=1, type=int, help="Fusion interval in VLFuse.")
    parser.add_argument('--fusion_last_vis', default=False, action='store_true', help = 'Whether to fuse the last layer of the vision features.')
    parser.add_argument('--lang_aux_loss', default=False, action='store_true', help = 'Whether to use aux loss to calculate the loss functions.')
    parser.add_argument('--separate_bidirectional', default=False, action='store_true', help = 'For GLIP_attn, we perform separate attention for different levels of features.')
    parser.add_argument('--do_lang_proj_outside_checkpoint', default=False, action='store_true', help = 'Use feature resizer to project the concatenation of interactive language features to the dimension of language embeddings.')
    parser.add_argument('--stable_softmax_2d', default=False, action='store_true', help = 'Use "attn_weights = attn_weights - attn_weights.max()" during BiMultiHeadAttention in VLFuse.')
    parser.add_argument('--clamp_min_for_underflow', default=False, action='store_true', help = 'Clamp attention weights (before softmax) during BiMultiHeadAttention in VLFuse.')
    parser.add_argument('--clamp_max_for_overflow', default=False, action='store_true', help = 'Clamp attention weights (before softmax) during BiMultiHeadAttention in VLFuse.')


    # Cross-Modal Pretraining parameters
    parser.add_argument(
        "--cross_modal_pretrain",
        dest="cross_modal_pretrain",
        action="store_true",
        help="Whether to perform cross modal pretraining on VG",
    ) # Only one of --coco, --hoi and --cross_modal_pretrain can be True.
    parser.add_argument(
        "--verb_tagger",
        dest="verb_tagger",
        action="store_true",
        help="Whether to perform verb tagging pre-training",
    )
    parser.add_argument('--label_noise_scale', default=0.2, type=float,
                        help="label noise ratio to flip")
    parser.add_argument('--box_noise_scale', default=0.4, type=float,
                        help="box noise scale to shift and scale")
    parser.add_argument('--pos_neg_ratio', default=0.5, type=float,
                        help="box noise scale to shift and scale")
    parser.add_argument('--relation_threshold', default=0., type=float,
                        help="This is used in the class MixedRelDetection.")
    parser.add_argument('--pair_overlap', default=False, action='store_true', 
                        help = "Whether to use 'overlap' as prior knowledge to filter relations.")
    parser.add_argument(
        "--subject_class",
        dest="subject_class",
        action="store_true",
        help="Whether to classify the subject in a triplet",
    )
    parser.add_argument(
        "--use_no_verb_token",
        dest="use_no_verb_token",
        action="store_true",
        help="Whether to use No_verb_token",
    )
    parser.add_argument(
        "--use_no_obj_token",
        dest="use_no_obj_token",
        action="store_true",
        help="Whether to use No_obj_token",
    )
    parser.add_argument(
        "--postprocess_no_sigmoid",
        dest="postprocess_no_sigmoid",
        action="store_true",
        help="Whether to use sigmoid function for postprocessing on verb scores",
    )
    parser.add_argument(
        "--use_aliases",
        dest="use_aliases",
        action="store_true",
        help="Whether to use aliases to reduce label redundancy.",
    )
    parser.add_argument(
        "--use_all_text_labels",
        dest="use_all_text_labels",
        action="store_true",
        help="Whether to use all text labels as input.",
    )
    parser.add_argument(
        "--zero_shot_eval",
        default = None,
        choices = ("hico", "v-coco"),
    )
    parser.add_argument(
        '--negative_text_sampling', 
        default=0, 
        type=int)
    parser.add_argument(
        '--sampling_stategy', 
        type=str, 
        default=None,
        help="String to be parsed as sampling strategies for object and verb sampling.")
    parser.add_argument(
        "--giou_verb_label",
        dest="giou_verb_label",
        action="store_true",
        help="Whether to use sub's and obj's giou as an indicator for a verb soft label.",
    )
    parser.add_argument(
        "--verb_curing",
        dest="verb_curing",
        action="store_true",
        help="Whether to use curing score to suppress verb results.",
    )
    parser.add_argument(
        "--pseudo_verb",
        dest="pseudo_verb",
        action="store_true",
        help="Whether to use pseudo labels to overcome semantic ambiguity.",
    )
    parser.add_argument(
        '--naive_obj_smooth', 
        default=0, 
        type=float,
        help="Use the most naive version of label smoothing for subs and objs."
    )
    parser.add_argument(
        '--naive_verb_smooth', 
        default=0, 
        type=float,
        help="Use the most naive version of label smoothing for verbs."
    )
    parser.add_argument(
        "--triplet_filtering",
        dest="triplet_filtering",
        action="store_true",
        help="Whether to use triplet_filtering to filter out untrustworthy triplets during pre-training.",
    )
    parser.add_argument(
        "--masked_entity_modeling",
        default = None,
        choices = ("subobj"),
    )
    parser.add_argument(
        "--contrastive_loss_hdim",
        type=int,
        default=64,
        help="Projection head output size before computing normalized temperature-scaled cross entropy loss",
    )
    parser.add_argument(
        "--temperature_NCE", type=float, default=0.07, help="Temperature in the  temperature-scaled cross entropy loss"
    )
    parser.add_argument(
        "--no_pass_pos_and_query",
        dest="pass_pos_and_query",
        action="store_false",
        help="Disables passing the positional encodings to each attention layers",
    )
    parser.add_argument(
        "--text_encoder_type",
        default="roberta-base",
        choices=("roberta-base", "distilroberta-base", "roberta-large", "bert-base-uncased", "bert-base-cased"),
    )
    parser.add_argument(
        "--freeze_text_encoder", action="store_true", help="Whether to freeze the weights of the text encoder"
    )
    parser.add_argument(
        "--local_files_only_text_encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load the text encoder only from the local HuggingFace cache.",
    )
    parser.add_argument(
        "--use_text_verb_prior",
        action="store_true",
        help="Use an RLIP-style text encoder to build verb prototypes inside ParSe_Clip while keeping the visual anticipation path.",
    )
    parser.add_argument(
        "--text_guided_decoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let text label memory guide verb/anticipation decoder queries before they attend to image regions.",
    )
    parser.add_argument(
        "--text_guided_decoder_scale",
        default=1.0,
        type=float,
        help="Residual scale for text-guided query refinement inside the decoder.",
    )
    
    # Zero-shot setting
    parser.add_argument(
        '--few_shot_transfer',
        default=100,
        type=int,
        choices=[1, 10, 100],
    )
    parser.add_argument(
        '--zero_shot_setting',
        default=None,
        type=str,
        choices=[None, 'UC-RF', 'UC-NF', 'UO', 'UV'],
    )
    parser.add_argument(
        '--relation_label_noise',
        default=0,
        type=int,
        choices=[0, 10, 30, 50],
    )



    # HOI eval parameters
    parser.add_argument('--use_nms_filter', action='store_true', help='Use pair nms filter, default not use')
    parser.add_argument('--thres_nms', default=0.7, type=float, help='Threshold for the pairwise NMS')
    parser.add_argument('--nms_alpha', default=1.0, type=float)
    parser.add_argument('--nms_beta', default=0.5, type=float)
    parser.add_argument('--thres_nms_phr', default=0.5, type=float, help='Threshold for the phrase NMS, only available when the task includes relation detection.')


    # Loss
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")
    parser.add_argument('--entropy_bound', action = 'store_true',
                        help='Enable the loss to bound the entropy for the gaussian distribution')
    parser.add_argument('--kl_divergence', action = 'store_true',
                        help='Enable the loss to bound the shape for the gaussian distribution')
    parser.add_argument('--verb_gt_recon', action = 'store_true',
                        help='Enable the loss for recondtructing the gt labels.')
    parser.add_argument('--ranking_verb', action = 'store_true',
                        help='Enable the loss for ranking verbs.')
    parser.add_argument('--no_verb_bce_focal', action = 'store_true',
                        help='Disable the loss for loss_verb_labels.')
    parser.add_argument('--verb_hm', action = 'store_true',
                        help='Enable the heatmap loss DETRHOIhm.')
    parser.add_argument('--semantic_similar', action = 'store_true',
                        help='Enable the loss for semantic similarity.')
    parser.add_argument('--verb_threshold', action = 'store_true',
                        help='Enable the loss for verb similarity.')


    # * Matcher
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_cost_obj_class', default=1, type=float,
                        help="Object class coefficient in the matching cost")
    parser.add_argument('--set_cost_verb_class', default=1, type=float,
                        help="Verb class coefficient in the matching cost")

    # * Loss coefficients
    parser.add_argument('--mask_loss_coef', default=1, type=float)
    parser.add_argument('--dice_loss_coef', default=1, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--obj_loss_coef', default=1, type=float)
    parser.add_argument('--verb_loss_coef', default=1, type=float)
    parser.add_argument(
        '--anticipation_verb_coef',
        default=0.8,
        type=float,
        help='Total loss weight allocated across future-horizon verb losses.',
    )
    parser.add_argument(
        '--anticipation_horizon_gamma',
        default=0.7,
        type=float,
        help='Geometric decay factor used to distribute anticipation_verb_coef across horizons [1,3,5,7].',
    )
    parser.add_argument(
        '--anticipation_ramp_epochs',
        default=8,
        type=int,
        help='Linearly ramp future/anticipation-specific loss weights over the first N epochs.',
    )
    parser.add_argument(
        '--anticipation_ramp_start_factor',
        default=0.25,
        type=float,
        help='Starting multiplier for anticipation-specific loss weights at epoch 0 before ramping to 1.0.',
    )
    parser.add_argument(
        '--detection_frame_weighting',
        default='uniform',
        choices=['uniform', 'linear'],
        help='Temporal weighting scheme for clip-mode detection matching and losses.',
    )
    parser.add_argument(
        '--detection_frame_weight_power',
        default=1.0,
        type=float,
        help='Exponent applied to the detection temporal weighting profile.',
    )
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")
    parser.add_argument('--entropy_bound_coef', default=0.01, type=float)
    parser.add_argument('--kl_divergence_coef', default=0.01, type=float)
    parser.add_argument('--verb_gt_recon_coef', default=1, type=float)
    parser.add_argument('--ranking_verb_coef', default=1, type=float)
    parser.add_argument('--verb_hm_coef', default=1, type=float)
    parser.add_argument('--exponential_hyper', default=0.8, type=float)
    parser.add_argument('--exponential_loss', action = 'store_true',
                        help='Enable the exponentially increasing loss coef.')
    parser.add_argument('--semantic_similar_coef', default=1, type=float)
    parser.add_argument('--verb_threshold_coef', default=1, type=float)
    parser.add_argument('--masked_loss_coef', default=1, type=float)
    

    # dataset parameters
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', type=str)
    parser.add_argument('--coco_panoptic_path', type=str)
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--hoi_path', type=str)
    parser.add_argument('--vg_path', type=str)
    parser.add_argument('--o365_path', type=str)
    parser.add_argument('--hico_path', type=str)
    parser.add_argument('--oi_sgg_path', type=str)
    parser.add_argument('--mixed_anno_file', type=str, 
                        help = "The mixed annotation file. One json for multiple datasets.")
    parser.add_argument('--keep_names_freq_file', type=str, 
                        help = "The mixed keep_names_freq file. One json for multiple datasets.")
    parser.add_argument('--hico_rel_anno_file', type=str, 
                        help = "The annotation file for Objects365 relation detection, used in the ConcatDataset mode.")
    parser.add_argument('--o365_rel_anno_file', type=str, 
                        help = "The annotation file for Objects365 relation detection, used in the ConcatDataset mode.")
    parser.add_argument('--coco_rel_anno_file', type=str, 
                        help = "The annotation file for COCO relation detection, used in the ConcatDataset mode.")
    parser.add_argument('--vg_rel_anno_file', type=str, 
                        help = "The annotation file for VG relation detection, used in the ConcatDataset mode.")
    parser.add_argument('--vg_keep_names_freq_file', type=str, 
                        help = "The keep_names_freq file for VG relation detection.")
    parser.add_argument('--iterative_paradigm', type=str, help = "Enable pre-training on multiple datasets using gradient accumulation.")
    parser.add_argument('--gradient_strategy', default="vanilla", type=str,
                        choices=["vanilla", "gradient_accumulation"],
                        help = "Enable pre-training on multiple datasets using gradient accumulation.")
    parser.add_argument('--accum_step', type=int, help = "Accumulation step of gradient accumulation.")
    parser.add_argument('--gating_mechanism', default="GLIP", type=str,
                        choices=["GLIP", "Vtanh", "Etanh", "Stanh", "SDFtanh", "SFtanh", "SOtanh", "SXAc", "SDFXAc", "VXAc", "SXAcLN", "SDFXAcLN", "SDFOXAcLN", "MBF", "XGating"],
                        help = "The gating mechanism used to perform language-vision feature fusion.")
    parser.add_argument('--verb_query_tgt_type', default="vanilla", type=str,
                        choices=["vanilla", "MBF", "vanilla_MBF"],
                        help = "The method used to generate queries.")
    parser.add_argument('--use_horizon_query_embedding', action='store_true',
                        help='Add learnable horizon embeddings for anticipation queries at future 1/3/5/7.')
    parser.add_argument('--horizon_query_embed_scale', default=1.0, type=float,
                        help='Scale factor for horizon query embeddings.')
    parser.add_argument(
        '--anticipation_temporal_summary',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Build anticipation queries from an explicit temporal summary over the observed clip instead of only copying the last-frame query.',
    )
    parser.add_argument('--task_orth_coef', default=0.0, type=float,
                        help='Loss weight for task residual orthogonality (detection vs anticipation).')
    parser.add_argument('--horizon_orth_coef', default=0.0, type=float,
                        help='Loss weight for horizon residual orthogonality among anticipation 1/3/5/7.')

    parser.add_argument('--train_ratio', type=float, default=1)
    parser.add_argument('--val_ratio', type=float, default=0.3)
    parser.add_argument('--sample_mode', type=str, default='frame')
    parser.add_argument('--min_length', type=int, default=6)
    parser.add_argument('--max_length', type=int, default=6)
    parser.add_argument('--min_future', type=int, default=3)
    parser.add_argument(
        '--anticipation',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Enable anticipation mode. Pass --no-anticipation to disable future-horizon supervision and decoding.',
    )
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=6, type=int)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    
    parser.add_argument('--debug', action='store_true', help='use debug mode for training.')
    return parser


def main(args):
    if args.debug:
        os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"  # Reference: https://github.com/pytorch/pytorch/blob/master/docs/source/distributed.rst
        os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "INFO")
    def compute_anticipation_loss_scale(epoch):
        start_factor = float(args.anticipation_ramp_start_factor)
        if not 0.0 <= start_factor <= 1.0:
            raise ValueError("anticipation_ramp_start_factor must be in [0, 1].")
        ramp_epochs = int(args.anticipation_ramp_epochs)
        if ramp_epochs <= 0:
            return 1.0
        if ramp_epochs == 1:
            return 1.0
        progress = min(max(epoch, 0) / float(ramp_epochs - 1), 1.0)
        return start_factor + (1.0 - start_factor) * progress

    def build_epoch_weight_dict(base_weight_dict, epoch):
        weight_dict = copy.deepcopy(base_weight_dict)
        anticipation_scale = compute_anticipation_loss_scale(epoch)
        anticipation_keys = (
            'loss_verb_ce_f1',
            'loss_verb_ce_f3',
            'loss_verb_ce_f5',
            'loss_verb_ce_f7',
            'loss_task_orth',
            'loss_horizon_orth',
        )
        for key in anticipation_keys:
            if key in weight_dict:
                weight_dict[key] *= anticipation_scale
        return weight_dict, anticipation_scale

    ## Output_dir
    if args.eval:   
        output_dir = Path(args.resume).parent / "eval" if args.resume else Path(args.pretrained).parent / "eval"
    elif args.resume:
        timestamp = datetime.datetime.now().strftime("%m%d%H%M")
        output_dir = Path(args.resume).parent
        #output_dir = Path(args.output_dir) / timestamp
    else:
        timestamp = datetime.datetime.now().strftime("%m%d%H%M")
        output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)     # to save log file

    ## Initialize distributed mode
    utils.init_distributed_mode(args)
    utils.get_effective_batch_size(args)
    if args.debug:
        if utils.is_main_process():
            try:
                import debugpy
            except ImportError as exc:
                raise RuntimeError("Install debugpy to use --debug.") from exc
            debug_host = os.environ.get("DEBUG_HOST", "127.0.0.1")
            debug_port = int(os.environ.get("DEBUG_PORT", "5678"))
            debugpy.listen((debug_host, debug_port))
            print("Wait Debugger Connection")
            debugpy.wait_for_client()
            print("Debugger Attached")
        args.num_workers = 0  # for debug, set num_workers to 0
        os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    
    print(args)
    print(f"Effective_batch_size: {args.batch_size_effective}")
    
    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"
    if args.gradient_strategy == "gradient_accumulation":
        assert args.batch_size_total and args.batch_size_total % args.batch_size_effective == 0, "Total_batch_size should be multiple of effective_batch_size"
        args.accum_step = args.batch_size_total // args.batch_size_effective
        assert args.accum_step > 1, "accum_step should be larger than 1 for gradient accumulation"
    
    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ## Model
    model, criterion, postprocessors = build_model(args)
    device = torch.device(args.device)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    if model_has_text_encoder(model_without_ddp):
        print('The parameters are divided into three groups (with a text_encoder).')
        param_dicts = [
        {
            "params": [p for n, p in model_without_ddp.named_parameters() 
                if "backbone" not in n and "text_encoder" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model_without_ddp.named_parameters() 
                if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,},
        {
            "params": [p for n, p in model_without_ddp.named_parameters()
                if "text_encoder" in n and p.requires_grad],
            "lr":args.text_encoder_lr}
        ]
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                  weight_decay=args.weight_decay)
    else:
        print('The parameters are divided into two groups (without a text_encoder).')
        param_dicts = [
        {   
            "params": [p for n, p in model_without_ddp.named_parameters() 
                if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model_without_ddp.named_parameters() 
                if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,},
        ]
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                  weight_decay=args.weight_decay)
    if args.schedule is None:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    
    
    image_set_key = 'pretrain' if args.cross_modal_pretrain else 'train'
    dataset_train = build_dataset(image_set = image_set_key, args=args)
    
    if args.iterative_paradigm is None:
        if args.distributed:
            sampler_train = DistributedSampler(dataset_train, shuffle=True, seed=args.seed)   # seed should be the same for every process, don't use seed + rank
        else:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)

        batch_sampler_train = torch.utils.data.BatchSampler(
            sampler_train, args.batch_size, drop_last=True)
    else:
        assert args.distributed
        batch_sampler_train = BatchIterativeDistributedSampler(dataset_train,
                                                               args.batch_size,
                                                               args.iterative_paradigm,
                                                               drop_last=False)
    
    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers, worker_init_fn=utils.worker_init_fn)
    if not args.cross_modal_pretrain:
        # we do not need eval during pretraining.
        dataset_val = build_dataset(image_set='val', args=args)
        if args.distributed:
            sampler_val = DistributedSampler(dataset_val, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        data_loader_val = DataLoader(dataset_val, args.batch_size, sampler=sampler_val,
                        drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers, worker_init_fn=utils.worker_init_fn)


    if args.dataset_file == "coco_panoptic":
        # We also evaluate AP during panoptic training, on original coco DS
        coco_val = datasets.coco.build("val", args)
        base_ds = get_coco_api_from_dataset(coco_val)
    elif args.dataset_file == "coco":
        base_ds = get_coco_api_from_dataset(dataset_val)

    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu')
        model_without_ddp.detr.load_state_dict(checkpoint['model'])

    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True, weights_only=False)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        load_info = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        print('Resuming ' + str(args.resume) + ' ...')
        print('Loading Info: ' + str(load_info))

        if not args.eval and 'optimizer' in checkpoint and 'epoch' in checkpoint:
            opt_params = copy.deepcopy(optimizer.param_groups)
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
            except ValueError:
                print(
                    'Optimizer state was not restored because its parameter groups '
                    'do not match the current model.'
                )
            else:
                for pg, pg_old in zip(optimizer.param_groups, opt_params):
                    pg['lr'] = pg_old['lr']
                    pg['initial_lr'] = pg_old.get('initial_lr', pg_old['lr'])

                if args.schedule is None and 'lr_scheduler' in checkpoint:
                    lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

                    args.override_resumed_lr_drop = True
                    if args.override_resumed_lr_drop:
                        print('Warning: (hack) args.override_resumed_lr_drop is set to True, so args.lr_drop would override lr_drop in resumed lr_scheduler.')
                        lr_scheduler.step_size = args.lr_drop  # for StepLR
                        #lr_scheduler.milestones = Counter(args.lr_drop)  # for MultiStepLR
                        lr_scheduler.base_lrs = list(map(lambda group: group['initial_lr'], optimizer.param_groups))
                    lr_scheduler.step(lr_scheduler.last_epoch)

            args.start_epoch = checkpoint['epoch'] + 1
            print(f"Resume args.start_epoch={args.start_epoch}.")
    
    elif args.pretrained:
        checkpoint = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        if args.DETRHOI or args.DETRHOI_Clip:
            checkpoint = utils.filter_query_embed(checkpoint, args, model_query_weight=model_without_ddp.query_embed.weight.cpu())
        if args.DDETRHOI or args.ParSeD or args.RLIP_ParSeD or args.RLIP_ParSeD_v2 or args.ParSeD_Clip or args.RLIP_ParSeD_Clip_v2:
            share_verb_query = True if args.RLIP_ParSeD_v2 else False
            checkpoint = utils.filter_ckpt_query_embed_ddetr(checkpoint, num_queries = args.num_queries, num_obj=args.num_obj_classes, num_verb=args.num_verb_classes, model_query_weight=model_without_ddp.query_embed.weight.cpu(), share_verb_query = share_verb_query)
        if args.ParSe or args.RLIP_ParSe or args.RLIP_ParSe_v2 or args.ParSe_Clip or args.RLIP_ParSe_Clip or args.RLIP_ParSe_Clip_v2:
            print('Pairwise filtering for queries: ', args.num_queries)
            checkpoint = utils.pairwise_filter_ckpt_query_embed(checkpoint,  args, model_query_weight=model_without_ddp.query_embed.weight.cpu())
        elif args.ParSeDABDDETR or args.RLIP_ParSeDA_v2:
            checkpoint = utils.filter_ckpt_tgt_anchor(checkpoint, args, model_query_weight=None)
        #checkpoint['model'].pop('query_embed.weight', None)
        # For VidHOI, we reinitialize the decoder query embeddings instead of
        # loading query_embed.weight from the pretrained checkpoint.
        #checkpoint['model'].pop('obj_class_embed.weight', None)
        #checkpoint['model'].pop('obj_class_embed.bias', None)
        #checkpoint['model'].pop('verb_class_embed.weight', None)
        #checkpoint['model'].pop('verb_class_embed.bias', None)
        load_info = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        print('Loading ' + str(args.pretrained) + ' ...')
        #print('Loading Info: ' + str(load_info))
        print(f'missing keys:\n{load_info[0]}, \nunexpected keys:\n{load_info[1]}')
        # print('Loading Info: ' + str(load_info[0]))

        if args.frozen_vision:
            frozen_dict = ['backbone.0.body.layer1', 'backbone.0.body.layer2']
            # frozen_dict = ['transformer.decoder.','transformer.encoder.', 'backbone.','input_proj.',
            #                'obj_bbox_embed.','query_embed.','sub_bbox_embed.','obj_class_embed.']
            # frozen_dict2 = ['transformer.decoder.','transformer.encoder.', 'backbone.','input_proj.',
            #                'obj_bbox_embed.','sub_bbox_embed.']
            # frozen_dict3 = ['transformer.decoder.','transformer.encoder.', 'backbone.','input_proj.']
            # frozen_dict4 = ['transformer.encoder.', 'backbone.','input_proj.']
            # frozen_dict5 = ['backbone.']
            print('Free parameters:')
            for n, p in model_without_ddp.named_parameters():
                # if 'class_embed' in n:
                #     print(n)
                in_flag = 0
                for f in frozen_dict:
                    if f in n:
                        p.requires_grad = False
                        in_flag = 1
                        continue
                if in_flag == 0:
                    print(n)
        elif args.unfrozen_params:
            unfrozen_dict = ['transformer.text_encoder.']
            print('Free parameters:')
            for n, p in model_without_ddp.named_parameters():
                p.requires_grad = False

                in_flag = 0
                for f in unfrozen_dict:
                    if f in n:
                        p.requires_grad = True
                        in_flag = 1
                        continue
                if in_flag == 1:
                    print(n)
        elif args.frozen_detection:
            frozen_dict = ['backbone.', 'transformer.encoder.', 'transformer.ho_decoder.', 
                           'input_proj.',] # 'query_embed.']
            # frozen_dict2 = ['transformer.decoder.','transformer.encoder.', 'backbone.','input_proj.',
            #                'obj_bbox_embed.','sub_bbox_embed.']
            # frozen_dict3 = ['transformer.decoder.','transformer.encoder.', 'backbone.','input_proj.']
            # frozen_dict4 = ['transformer.encoder.', 'backbone.','input_proj.']
            # frozen_dict5 = ['backbone.']
            print('Free parameters:')
            for n, p in model_without_ddp.named_parameters():
                # if 'class_embed' in n:
                #     print(n)
                in_flag = 0
                for f in frozen_dict:
                    if f in n:
                        p.requires_grad = False
                        in_flag = 1
                        continue
                if in_flag == 0:
                    print(n)
        else:
            print('Do not freeze any parameters.')
    else:
        print('Not Loading resume or pretrained model...')
                        

    if args.eval:
        if args.hoi:
            if model_uses_text_inputs(model_without_ddp):
                # test_stats = evaluate_hoi_with_text_matching_uniformity(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)
                test_stats = evaluate_hoi_with_text(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)
            else:
                test_stats = evaluate_hoi(args.dataset_file, model, postprocessors, data_loader_val, args.subject_category_id, device, args)
            
            if args.output_dir and utils.is_main_process():
                test_stats={'epoch': args.start_epoch, **test_stats}
                with (output_dir / "log.jsonl").open("a") as f:
                    f.write(json.dumps(test_stats) + "\n")
            return
        elif args.sgg:
            if model_uses_text_inputs(model_without_ddp):
                test_stats = evaluate_sgg_with_text(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, device, args)
            return
        else:
            test_stats, coco_evaluator = evaluate(model, criterion, postprocessors,
                                                  data_loader_val, base_ds, device, args.output_dir)
            if args.output_dir:
                utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")
            return

    def _to_float(value, default=0.0):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return default if number != number else number  # NaN check

    best_test = {
        "metric": float("-inf"),
        "metric_epoch": -1,
        "mAP": float("-inf"),
        "mAP_epoch": -1,
    }
    if args.output_dir:
        log_path = output_dir / "log.jsonl"
        if log_path.exists():
            try:
                with log_path.open("r") as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        logged_epoch = row.get("epoch")
                        logged_map = row.get("test_mAP", row.get("mAP"))
                        if logged_epoch is None or logged_map is None:
                            continue
                        logged_epoch = int(logged_epoch)
                        logged_map = _to_float(logged_map, default=float("-inf"))
                        if logged_map > best_test["mAP"]:
                            best_test["mAP"] = logged_map
                            best_test["mAP_epoch"] = logged_epoch
                        metric = (
                            logged_map
                            + _to_float(row.get("test_mAP_f1", row.get("mAP_f1")), default=0.0)
                            + _to_float(row.get("test_mAP_f3", row.get("mAP_f3")), default=0.0)
                        )
                        if metric > best_test["metric"]:
                            best_test["metric"] = metric
                            best_test["metric_epoch"] = logged_epoch
            except OSError:
                pass

    print("Start training")
    start_time = time.time()
    base_weight_dict = copy.deepcopy(criterion.weight_dict)
    for epoch in range(args.start_epoch, args.epochs):
        criterion.weight_dict, anticipation_loss_scale = build_epoch_weight_dict(base_weight_dict, epoch)
        if utils.is_main_process():
            print(
                "Epoch {} loss weights: anticipation_scale={:.4f}, f1={:.4f}, f3={:.4f}, f5={:.4f}, f7={:.4f}, task_orth={:.4f}, horizon_orth={:.4f}".format(
                    epoch,
                    anticipation_loss_scale,
                    criterion.weight_dict.get('loss_verb_ce_f1', 0.0),
                    criterion.weight_dict.get('loss_verb_ce_f3', 0.0),
                    criterion.weight_dict.get('loss_verb_ce_f5', 0.0),
                    criterion.weight_dict.get('loss_verb_ce_f7', 0.0),
                    criterion.weight_dict.get('loss_task_orth', 0.0),
                    criterion.weight_dict.get('loss_horizon_orth', 0.0),
                )
            )
        if args.distributed:
            if args.iterative_paradigm is None:
                sampler_train.set_epoch(epoch)
            else:
                batch_sampler_train.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, args = args)
        train_stats['anticipation_loss_scale'] = anticipation_loss_scale
        if args.output_dir:
            checkpoint_path = output_dir / "checkpoint.pth"
            if args.schedule is None:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)
            else:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)
            if utils.is_main_process():
                print('Saving model to ' + str(checkpoint_path))

        # lr scheduling and checkpointing happen after evaluation
        coco_evaluator = None   #skip the saving of coco_evaluator
        test_stats = None
        if args.hoi:   
            if model_uses_text_inputs(model_without_ddp): # cross-modal-matching eval
                # if epoch<=2 or epoch>=35:
                test_stats = evaluate_hoi_with_text(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)
            elif not args.cross_modal_pretrain:
                # if epoch<=2 or epoch>=55 or args.frozen_vision:
                #     test_stats = evaluate_hoi(args.dataset_file, model, postprocessors, data_loader_val, args.subject_category_id, device, args)
                #     coco_evaluator = None
                if epoch  % 1 == 0 or epoch>20:
                    test_stats = evaluate_hoi(args.dataset_file, model, postprocessors, data_loader_val, args.subject_category_id, device, args)
                #pass
        elif args.sgg:
            if model_uses_text_inputs(model_without_ddp):
                test_stats = evaluate_sgg_with_text(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, device, args)
        elif args.coco:
            test_stats, coco_evaluator = evaluate(
                model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir
            )

        is_best_map = False
        if test_stats is not None:
            current_map_raw = test_stats.get("mAP", None)
            if current_map_raw is not None:
                current_map = _to_float(current_map_raw, default=float("-inf"))
                current_map_f1 = _to_float(test_stats.get("mAP_f1", 0.0), default=0.0)
                current_map_f3 = _to_float(test_stats.get("mAP_f3", 0.0), default=0.0)
                current_metric = current_map + current_map_f1 + current_map_f3

                if current_metric > best_test["metric"]:
                    best_test["metric"] = current_metric
                    best_test["metric_epoch"] = epoch

                if current_map > best_test["mAP"]:
                    best_test["mAP"] = current_map
                    best_test["mAP_epoch"] = epoch
                    is_best_map = True

        if (
            args.schedule is None
            and best_test["metric_epoch"] >= 0
            and epoch > best_test["metric_epoch"] + 9
            and epoch < args.lr_drop
        ):
            args.lr_drop = epoch
            lr_scheduler.step_size = args.lr_drop
            if utils.is_main_process():
                print(
                    f"Adjust lr_drop to {args.lr_drop} at epoch {epoch} (best_metric_epoch={best_test['metric_epoch']})."
                )

        if args.schedule is None:
            lr_scheduler.step(epoch)

        if args.output_dir:
            checkpoint_paths=[]
            save_this_epoch = (
                ((epoch + 1) % args.save_interval == 0)
                or (args.schedule is None and ((epoch + 1) % args.lr_drop == 0))
                or ((epoch + 1) == args.epochs)
            )
            if save_this_epoch:
                checkpoint_paths.append(output_dir / f'checkpoint{epoch:04}.pth')
            if is_best_map:
                checkpoint_paths.append(output_dir / "checkpoint_best.pth")
            
            for checkpoint_path in checkpoint_paths:
                if args.schedule is None:
                    utils.save_on_master({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'epoch': epoch,
                        'args': args,
                    }, checkpoint_path)
                else:
                    utils.save_on_master({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'args': args,
                    }, checkpoint_path)
                    print('Saving model to ' + str(checkpoint_path))

        if test_stats is not None:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}
        log_stats=utils.sort_log_dict(log_stats)

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.jsonl").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

            # for evaluation logs
            if coco_evaluator is not None:
                (output_dir / 'eval').mkdir(exist_ok=True)
                if "bbox" in coco_evaluator.coco_eval:
                    filenames = ['latest.pth']
                    if epoch % 50 == 0:
                        filenames.append(f'{epoch:03}.pth')
                    for name in filenames:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                   output_dir / "eval" / name)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    return

if __name__ == '__main__':
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
    if dist.is_initialized() and dist.is_available():
        dist.destroy_process_group()
    # print(os.environ['TORCH_HOME'])
