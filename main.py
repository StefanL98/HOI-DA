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
import copy
import datetime
import json
import os
import random
import time
from pathlib import Path
import debugpy

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

import util.misc as utils
from datasets import build_dataset
from engine import evaluate_hoi, evaluate_hoi_with_text, model_uses_text_inputs, train_one_epoch
from models import build_model

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def model_has_text_encoder(model):
    transformer = getattr(model, "transformer", None)
    return hasattr(model, "text_encoder") or hasattr(transformer, "text_encoder")


def get_args_parser():
    parser = argparse.ArgumentParser('Video HOI training and evaluation', add_help=False)
    # Dataset
    parser.add_argument('--dataset_file', choices=('vidhoi', 'ag'), default='vidhoi')
    parser.add_argument('--hoi_path', type=str)
    # The default depends on --model_file (RLIP_ParSeDA is an image model), so it is resolved in main()
    parser.add_argument('--sample_mode', choices=('window', 'clip', 'frame'), default=None)
    parser.add_argument('--train_ratio', type=float, default=1)
    parser.add_argument('--val_ratio', type=float, default=1)
    parser.add_argument('--min_length', type=int, default=6)
    parser.add_argument('--max_length', type=int, default=6)
    parser.add_argument('--min_future', type=int, default=3)
    parser.add_argument('--num_obj_classes', type=int, default=80,
                        help="Number of object classes")
    parser.add_argument('--num_verb_classes', type=int, default=117,
                        help="Number of verb classes")
    parser.add_argument('--subject_category_id', default=0, type=int)
    # Run
    parser.add_argument('--name', default='',
                        help='optional prefix of the timestamped output dir')
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--save_interval', default=5, type=int)
    parser.add_argument('--pretrained', type=str, default='',
                        help='Pretrained model path')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--eval', action='store_true', help='evaluate mode')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--debug', action='store_true', help='use debug mode for training.')
    parser.add_argument('--use_nms_filter', action='store_true', help='Use pair nms filter, default not use')
    parser.add_argument('--thres_nms', default=0.7, type=float, help='Threshold for the pairwise NMS')
    parser.add_argument('--nms_alpha', default=1.0, type=float)
    parser.add_argument('--nms_beta', default=0.5, type=float)

    # DETR
    parser.add_argument('--model_file', required=True,
                        help='Model name, e.g. HOIDA, QPIC, QPIC_LSTM, RLIP_ParSeDA or RLIP_ParSeDA_LSTM.')
    parser.add_argument('--backbone', default='resnet50', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--load_backbone', default='supervised', type=str, choices=['swav', 'supervised'])
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--num_queries', default=100, type=int,
                        help="Number of query slots")
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--pre_norm', action='store_true')
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")

    # Swin
    parser.add_argument('--pretrained_swin', type=str, default='',
                        help='Pretrained model path for the swin backbone only')
    parser.add_argument('--use_checkpoint', action='store_true', help="Use gradient checkpointing to save memory, for swin")
    parser.add_argument('--drop_path_rate', default=0.2, type=float,
                        help="drop_path_rate applied in the Swin transformer.")
    parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')

    # Optimization
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--text_encoder_lr', default=5e-5, type=float)
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--num_workers', default=6, type=int)
    parser.add_argument('--accum_steps', '--accum_step', default=1, type=int,
                        help="Gradient accumulation steps (>1 enables accumulation). Logical batch = world_size * batch_size * accum_steps.")
    parser.add_argument('--gradient_strategy', choices=('vanilla', 'gradient_accumulation'), default='vanilla')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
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
    parser.add_argument('--lr_drop', default=51, type=int)
    parser.add_argument(
        "--multistep_interval",
        default=50,
        type=int,
        help="Epoch interval between two MultiStepLR drops.",
    )
    parser.add_argument("--fraction_warmup_steps", default=0.01, type=float, help="Fraction of total number of steps")

    # SemanticBranch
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
        "--use_no_obj_token",
        dest="use_no_obj_token",
        action="store_true",
        help="Whether to use No_obj_token",
    )
    parser.add_argument(
        "--use_text_verb_prior",
        action="store_true",
        help="Use an RLIP-style text encoder to build verb prototypes inside HOIDA while keeping the visual anticipation path.",
    )
    parser.add_argument(
        "--text_verb_prompt_style",
        default="label",
        choices=("label", "vidhoi_natural"),
        help="How to render verb labels before sending them to the text encoder.",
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

    # Anticipation
    parser.add_argument(
        '--anticipation',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Enable anticipation mode. Pass --no-anticipation to disable future-horizon supervision and decoding.',
    )
    parser.add_argument('--use_task_query_embedding', action='store_true',
                        help='Add learnable task embeddings to detection and anticipation queries.')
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
    parser.add_argument('--task_orth_coef', default=0.0, type=float, help='Detection and anticipation orthogonality loss weight.')
    parser.add_argument('--horizon_orth_coef', default=0.0, type=float, help='Orthogonality loss weight across anticipation horizons.')

    # Loss
    parser.add_argument('--verb_loss_type', default='focal',
                        choices=('focal', 'focal_without_sigmoid', 'bce', 'focal_bce', 'asymmetric_bce'),
                        help='Loss type for the verb classification')
    parser.add_argument('--obj_loss_type', default='cross_entropy',
                        choices=('cross_entropy', 'cross_entropy_with_tem'),
                        help='Loss type for the obj (sub) classification')
    parser.add_argument(
        "--giou_verb_label",
        dest="giou_verb_label",
        action="store_true",
        help="Whether to use sub's and obj's giou as an indicator for a verb soft label.",
    )
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_cost_obj_class', default=1, type=float,
                        help="Object class coefficient in the matching cost")
    parser.add_argument('--set_cost_verb_class', default=1, type=float,
                        help="Verb class coefficient in the matching cost")
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--obj_loss_coef', default=1, type=float)
    parser.add_argument('--verb_loss_coef', default=1, type=float)
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")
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

    # Baseline
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--enc_n_points', default=4, type=int)
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--lstm_train_obj_clf', action='store_true',
                        help='QPIC_LSTM only: un-freeze obj_class_embed and add the obj_labels loss. '
                             'Required when transferring to a dataset with a different object vocabulary.')
    parser.add_argument('--fusion_type', default = "no_fusion", choices = ("MDETR_attn", "GLIP_attn", "no_fusion"), )
    parser.add_argument('--fusion_interval', default=1, type=int, help="Fusion interval in VLFuse.")
    parser.add_argument('--fusion_last_vis', default=False, action='store_true', help = 'Whether to fuse the last layer of the vision features.')
    parser.add_argument('--lang_aux_loss', default=False, action='store_true', help = 'Whether to use aux loss to calculate the loss functions.')
    parser.add_argument('--gating_mechanism', default="GLIP", type=str,
                        choices=["GLIP", "Vtanh", "Etanh", "Stanh", "SDFtanh", "SFtanh", "SOtanh", "SXAc", "SDFXAc", "VXAc", "SXAcLN", "SDFXAcLN", "SDFOXAcLN", "MBF", "XGating"],
                        help = "The gating mechanism used to perform language-vision feature fusion.")
    parser.add_argument('--verb_query_tgt_type', default="vanilla", type=str,
                        choices=["vanilla", "MBF", "vanilla_MBF"],
                        help = "The method used to generate queries.")
    parser.add_argument('--use_checkpoint_fusion', default=False, action='store_true', help = 'Use checkpoint to save memory.')
    parser.add_argument('--separate_bidirectional', default=False, action='store_true', help = 'For GLIP_attn, we perform separate attention for different levels of features.')
    parser.add_argument('--do_lang_proj_outside_checkpoint', default=False, action='store_true', help = 'Use feature resizer to project the concatenation of interactive language features to the dimension of language embeddings.')
    parser.add_argument('--stable_softmax_2d', default=False, action='store_true', help = 'Use "attn_weights = attn_weights - attn_weights.max()" during BiMultiHeadAttention in VLFuse.')
    parser.add_argument('--clamp_min_for_underflow', default=False, action='store_true', help = 'Clamp attention weights (before softmax) during BiMultiHeadAttention in VLFuse.')
    parser.add_argument('--clamp_max_for_overflow', default=False, action='store_true', help = 'Clamp attention weights (before softmax) during BiMultiHeadAttention in VLFuse.')

    return parser


def main(args):
    if args.sample_mode == 'frame':
        args.anticipation = False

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
    else:
        timestamp = datetime.datetime.now().strftime("%m%d%H%M")
        output_dir = Path(args.output_dir) / (f"{args.name}_{timestamp}" if args.name else timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)     # to save log file

    ## Initialize distributed mode
    utils.init_distributed_mode(args)
    utils.get_effective_batch_size(args)
    print(f"git:\n  {utils.get_sha()}\n")
    
    if args.debug:
        if utils.is_main_process():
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
    
    assert args.accum_steps >= 1, "--accum_steps must be >= 1"
    if args.gradient_strategy == "gradient_accumulation":
        assert args.accum_steps > 1, "gradient_accumulation needs --accum_steps > 1"
    elif args.accum_steps > 1:
        args.gradient_strategy = "gradient_accumulation"
    args.accum_step = args.accum_steps  # read by engine.train_one_epoch
    print(f"Logical batch size: {args.batch_size_effective * args.accum_steps} "
          f"(effective batch {args.batch_size_effective} x accum_steps {args.accum_steps})")
    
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
    if args.distributed and not args.eval:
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
    
    
    dataset_val = build_dataset(image_set='val', args=args)
    if args.distributed:
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    data_loader_val = DataLoader(
        dataset_val, args.batch_size, sampler=sampler_val, drop_last=False,
        collate_fn=utils.collate_fn, num_workers=args.num_workers, worker_init_fn=utils.worker_init_fn,
    )

    if not args.eval:
        dataset_train = build_dataset(image_set='train', args=args)
        if args.distributed:
            sampler_train = DistributedSampler(dataset_train, shuffle=True, seed=args.seed)
        else:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)
        batch_sampler_train = torch.utils.data.BatchSampler(sampler_train, args.batch_size, drop_last=True)
        data_loader_train = DataLoader(
            dataset_train, batch_sampler=batch_sampler_train, collate_fn=utils.collate_fn,
            num_workers=args.num_workers, worker_init_fn=utils.worker_init_fn,
        )

    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True, weights_only=False)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        load_info = model_without_ddp.load_state_dict(checkpoint['model'])
        print('Resuming ' + str(args.resume) + ' ...')
        print('Loading Info: ' + str(load_info))

        if not args.eval and 'optimizer' in checkpoint and 'epoch' in checkpoint:
            opt_params = copy.deepcopy(optimizer.param_groups)
            optimizer.load_state_dict(checkpoint['optimizer'])

            for pg, pg_old in zip(optimizer.param_groups, opt_params):
                pg['lr'] = pg_old['lr']
                pg['initial_lr'] = pg_old.get('initial_lr', pg_old['lr'])

            if args.schedule is None and 'lr_scheduler' in checkpoint:
                lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
                # Override the step_size and base_lrs to match the current args, in case they differ from the checkpoint.
                lr_scheduler.step_size = args.lr_drop
                lr_scheduler.base_lrs = [group['initial_lr'] for group in optimizer.param_groups]
                lr_scheduler.step(lr_scheduler.last_epoch)

            args.start_epoch = checkpoint['epoch'] + 1
            print(f"Resume args.start_epoch={args.start_epoch}.")
    
    elif args.pretrained:
        checkpoint = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        if args.model_file == 'HOIDA':
            print('Pairwise filtering for queries: ', args.num_queries)
            checkpoint = utils.pairwise_filter_ckpt_query_embed(
                checkpoint, args, model_query_weight=model_without_ddp.query_embed.weight.cpu()
            )
        elif args.model_file == 'QPIC':
            # detach: query_embed.weight is a Parameter; keep the autograd graph out of the state_dict to be loaded
            checkpoint = utils.filter_query_embed(
                checkpoint, args,
                model_query_weight=model_without_ddp.query_embed.weight.detach().cpu(),  # Tensor (num_queries, hidden_dim)
            )
        elif args.model_file == 'RLIP_ParSeDA':
            checkpoint = utils.filter_ckpt_tgt_anchor(
                checkpoint, args, model_state_dict=model_without_ddp.state_dict()
            )
        elif args.model_file in ('RLIP_ParSeDA_LSTM', 'QPIC_LSTM'):
            # Two kinds of checkpoint land here:
            #  - an image-HOI checkpoint (RLIP_ParSeDA / QPIC) for training the LSTM
            #    from scratch: needs the 'backbone.' prefix, since the LSTM model wraps
            #    the image model as self.backbone;
            #  - a full *_LSTM checkpoint for cross-dataset transfer: already named right.
            is_lstm_ckpt = any(k.startswith('temporal_encoder.') for k in checkpoint['model'])
            if not is_lstm_ckpt:
                prefixed = {'backbone.' + k: v for k, v in checkpoint['model'].items()}
                if args.model_file == 'QPIC_LSTM':
                    # Warm-start the new clip-level verb head from the pretrained per-frame one.
                    for suffix in ('weight', 'bias'):
                        src = f'verb_class_embed.{suffix}'
                        if src in checkpoint['model']:
                            prefixed[f'verb_clf.{suffix}'] = checkpoint['model'][src]
                checkpoint['model'] = prefixed
            print(f"Pretrained checkpoint type: {'*_LSTM (transfer)' if is_lstm_ckpt else 'image-HOI'}")
            # Drop heads whose width no longer matches — a different dataset means a
            # different label space. load_state_dict(strict=False) tolerates missing and
            # unexpected keys but still raises on a shape mismatch, so filter them here.
            model_sd = model_without_ddp.state_dict()
            dropped = [k for k, v in checkpoint['model'].items()
                       if k in model_sd and model_sd[k].shape != v.shape]
            for k in dropped:
                del checkpoint['model'][k]
            if dropped:
                print(f'Dropped {len(dropped)} shape-mismatched keys (re-initialised): {dropped}')
        load_info = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        print('Loading ' + str(args.pretrained) + ' ...')
        print(f'missing keys:\n{load_info[0]}, \nunexpected keys:\n{load_info[1]}')
        

    if args.eval:
        if model_uses_text_inputs(model_without_ddp):
            # test_stats = evaluate_hoi_with_text_matching_uniformity(args.dataset_file, model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)
            test_stats = evaluate_hoi_with_text(model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)
        else:
            test_stats = evaluate_hoi(model, postprocessors, data_loader_val, args.subject_category_id, device, args)
        if utils.is_main_process():
            with (output_dir / "log.jsonl").open("a") as f:
                f.write(json.dumps({'epoch': args.start_epoch, **test_stats}) + "\n")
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

    # Keep the last checkpoint trained at the old learning rate.
    # StepLR is checked separately because its drop interval can change during training.
    if args.schedule is not None and args.schedule.startswith("multistep"):
        pre_drop_epochs = {m - 1 for m in range(args.lr_drop, args.epochs, args.multistep_interval)}
    elif args.schedule in ("step", "linear_with_warmup"):
        pre_drop_epochs = {m - 1 for m in range(args.lr_drop, args.epochs, args.lr_drop)}
    else:
        pre_drop_epochs = set()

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
            sampler_train.set_epoch(epoch)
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

        # Release unused CUDA allocator blocks before evaluation.
        torch.cuda.empty_cache()

        test_stats = evaluate_hoi_with_text(model, postprocessors, data_loader_val, dataset_val, args.subject_category_id, device, args)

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
                or (epoch in pre_drop_epochs)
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

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    return

if __name__ == '__main__':
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
    if dist.is_initialized() and dist.is_available():
        dist.destroy_process_group()
