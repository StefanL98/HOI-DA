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
"""
Train and eval functions used in main.py
"""
import math
import os
import sys
from typing import Iterable
import copy
import itertools
from random import choice, uniform
import time
import contextlib
import numpy as np

import torch
import torch.nn.functional as F
import torch.distributed as dist
import util.misc as utils
from util.optim import adjust_learning_rate
from datasets.vidhoi_eval import VidHOIEvaluator

def model_uses_text_inputs(model):
    if hasattr(model, "supports_text_inputs"):
        return bool(model.supports_text_inputs)
    transformer = getattr(model, "transformer", None)
    return hasattr(model, "text_encoder") or hasattr(transformer, "text_encoder")


def model_requires_encode_and_save(model):
    if hasattr(model, "requires_encode_and_save"):
        return bool(model.requires_encode_and_save)
    transformer = getattr(model, "transformer", None)
    return hasattr(transformer, "text_encoder")


def _move_targets_to_device(targets, device):
    enabled_keys = {
        'sub_boxes',
        'obj_boxes',
        'obj_labels',
        'verb_labels',
        'valid',
        'valid_future',
        'verb_labels_future',
    }
    return [{k: v.to(device) if k in enabled_keys else v for k, v in t.items()} for t in targets]


def _get_text_inputs_for_targets(targets, dataset=None):
    if all('obj_classes' in t and 'verb_classes' in t for t in targets):
        return [(t['obj_classes'], t['verb_classes']) for t in targets]

    if dataset is not None and hasattr(dataset, 'object_text') and hasattr(dataset, 'verb_text'):
        return [(dataset.object_text, dataset.verb_text) for _ in targets]

    missing_keys = sorted({k for k in ('obj_classes', 'verb_classes') if any(k not in t for t in targets)})
    raise KeyError(f"Missing text labels in targets: {missing_keys}")


def log_none_grad_parameters(model, args=None, prefix=""):
    if args is None or not getattr(args, "debug", False):
        return

    module = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    missing = [
        name for name, param in module.named_parameters()
        if param.requires_grad and param.grad is None
    ]

    if missing:
        print(f"[rank{rank}] {prefix} parameters with grad=None ({len(missing)}):")
        for name in missing:
            print(f"[rank{rank}]   {name}")


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, args = None):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter("lr_backbone", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    if len(optimizer.param_groups) == 3:
        metric_logger.add_meter("lr_text_encoder", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter('obj_class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    num_training_steps = int(len(data_loader) * args.epochs)
    print_freq = 600
    m=model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    optimizer.zero_grad(set_to_none=True)
    counter=0
    
    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        curr_step = epoch * len(data_loader) + i
        is_accumulating = args.gradient_strategy == "gradient_accumulation"
        accumulation_group_start = (i // args.accum_step) * args.accum_step if is_accumulating else i
        accumulation_group_size = (
            min(args.accum_step, len(data_loader) - accumulation_group_start)
            if is_accumulating else 1
        )
        should_update = (
            not is_accumulating
            or (i + 1) % args.accum_step == 0
            or i + 1 == len(data_loader)
        )
        samples = samples.to(device)
        uses_text_inputs = model_uses_text_inputs(m)
        requires_encode_and_save = model_requires_encode_and_save(m)
        if uses_text_inputs:
            text = _get_text_inputs_for_targets(targets, data_loader.dataset)
            # NOTE: change the way of preparing text inputs.
            prompt= getattr(data_loader.dataset, 'verb_prompt', {})
            targets = _move_targets_to_device(targets, device)
            kwargs = {'targets':targets, 'text':text, 'prompt':prompt}
        else:
            targets = _move_targets_to_device(targets, device)
            kwargs = {'targets':targets}
        
        sync_context = (
            model.no_sync()
            if is_accumulating and not should_update and isinstance(model, torch.nn.parallel.DistributedDataParallel)
            else contextlib.nullcontext()
        )
        with sync_context:
            if requires_encode_and_save:
                kwargs = merge_batch_data(
                    kwargs,
                    use_no_obj_token=args.use_no_obj_token,
                    use_all_text_labels=getattr(args, 'use_all_text_labels', False),
                    negative_text_sampling=getattr(args, 'negative_text_sampling', 0),
                    sampling_stategy=getattr(args, 'sampling_stategy', None) or 'freq',
                    data_loader=data_loader,
                )
            if requires_encode_and_save:
                memory_cache = model(samples, encode_and_save=True, **kwargs)
                outputs = model(samples, encode_and_save=False, memory_cache=memory_cache, **kwargs)
            else:
                outputs = model(samples, **kwargs)
            
            loss_dict = criterion(outputs, targets)
            weight_dict = criterion.weight_dict
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

            if is_accumulating:
                # Scale the final partial group by the number of batches it contains.
                losses = losses / accumulation_group_size
                losses.backward()
                log_none_grad_parameters(model, args=args, prefix=f"epoch={epoch}, iter={i}")
            else:   # gradient_strategy == "vanilla"
                optimizer.zero_grad()
                losses.backward()
                log_none_grad_parameters(model, args=args, prefix=f"epoch={epoch}, iter={i}")
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        
        ## Gradient accumulation
        if is_accumulating and should_update:
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad()
            counter+=1
            if i==len(data_loader)-1:
                print(f'Optimizer step per epoch: {counter}')
        elif args.gradient_strategy == "vanilla":
            # Gradients were already clipped once, right after backward() above.
            # Clipping a second time here would rescale an already-rescaled norm,
            # silently shrinking the update again on every step.
            optimizer.step()
        
        ## Log all loss values    
        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}                                 

        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)


        if args.schedule is not None:
            adjust_learning_rate(
                optimizer,
                epoch,
                curr_step,
                num_training_steps=num_training_steps,
                args=args,
            )
        
        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'obj_class_error' in loss_dict_reduced.keys():
            metric_logger.update(obj_class_error=loss_dict_reduced['obj_class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(lr_backbone=optimizer.param_groups[1]["lr"])
        if len(optimizer.param_groups) == 3:
            metric_logger.update(lr_text_encoder=optimizer.param_groups[2]["lr"])

        # Release references to batch tensors before the next forward pass.
        samples = targets = kwargs = outputs = memory_cache = loss_dict = losses = None

        # print(loss_dict_reduced['sub_class_error'])
    
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, output_dir):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )
    
    print_freq = 100
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]
    return stats, coco_evaluator


@torch.no_grad()
def evaluate_hoi(model, postprocessors, data_loader, subject_category_id, device, args):
    model.eval()
    if os.environ.get('EVAL_PROFILE', '0') == '1':
        # Timing / memory numbers are only valid for a bare model on a single GPU.
        assert not isinstance(model, torch.nn.parallel.DistributedDataParallel), "EVAL_PROFILE=1: model must not be wrapped in DDP"
        assert utils.get_world_size() == 1, "EVAL_PROFILE=1 requires a single process (NPROC_PER_NODE=1)"

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    preds = []
    gts = []
    # filename_list = []
    print_freq = 500
    # Same measurement protocol as evaluate_hoi_with_text: only batches after the warmup are timed.
    warmup_batches = 30
    inf_total_time, n_clips, n_frames = 0, 0, 0
    sample_unit = 'frame' if args.sample_mode == 'frame' else 'clip'
    use_cuda = torch.device(device).type == 'cuda'
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for batch_i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # targets: tuple, len(tuple) = batch_size
        #          element in tuple: a dict, whose keys are ['orig_size', 'size', 'boxes', 'labels', 'id', 'hois']
                 
        # print(targets[0]['orig_size'])
        # print(targets[0]['size'])
        # print('')
        samples = samples.to(device)

        if batch_i == 0 and os.environ.get('EVAL_PROFILE', '0') == '1':
            # One-off, untimed profiling pass (aten ops only -> FLOPs are a lower bound; counted as 2*MACs).
            n_total = sum(p.numel() for p in model.parameters())
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Params: total {n_total / 1e6:.2f} M, trainable {n_train / 1e6:.2f} M")
            print(f"Input tensor (first batch): {tuple(samples.tensors.shape)}")
            from torch.utils.flop_counter import FlopCounterMode
            # enable_grad: FlopCounterMode's module tracker asserts on grad-less parameters under no_grad.
            with torch.enable_grad(), FlopCounterMode(display=False) as flop_counter:
                model(samples)
            print(f"GFLOPs per {sample_unit} (aten ops only; {samples.tensors.shape[0]} frames "
                  f"in {len(targets)} {sample_unit}(s)): "
                  f"{flop_counter.get_total_flops() / 1e9 / len(targets):.2f}")
            if use_cuda:
                # drop the grad-enabled profiling footprint from the reported peak
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        if use_cuda:
            torch.cuda.synchronize(device)   # H2D copy is not billed to the model
        start_time = time.perf_counter()
        with torch.inference_mode():
            outputs = model(samples)
            # outputs: a dict, whose keys are (['pred_obj_logits', 'pred_verb_logits',
            #                                'pred_sub_boxes', 'pred_obj_boxes', 'aux_outputs'])
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            # orig_target_sizes shape [bs, 2]
            results = postprocessors['hoi'](outputs, orig_target_sizes)
        if use_cuda:
            torch.cuda.synchronize(device)   # wait for queued kernels
        if batch_i >= warmup_batches:
            inf_total_time += time.perf_counter() - start_time
            n_clips += len(targets)
            n_frames += samples.tensors.shape[0]   # (batch*max_length, 3, H, W): one entry per frame

        # print(len(list(itertools.chain.from_iterable(utils.all_gather(results)))))
        # print(list(itertools.chain.from_iterable(utils.all_gather(results)))[0])
        
        # collect preds and gts from all ranks
        # clone: results were produced under inference_mode; make them ordinary tensors for the evaluator
        results=[{k: v.detach().cpu().clone() for k, v in r.items() if torch.is_tensor(v)} for r in results]
        preds.extend(list(itertools.chain.from_iterable(utils.all_gather(results))))
        # all rank must run this line to gather data
        # For avoiding a runtime error, the copy is used    
        # gts: merge ground truth batch data
        gts.extend(list(itertools.chain.from_iterable(utils.all_gather(copy.deepcopy(targets)))))
        
        # # Add for evaluation
        # filename_list += [t['filename'] for t in targets]

    if use_cuda:
        print(f"Peak GPU memory: allocated {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved(device) / 2**20:.0f} MiB")
    if inf_total_time > 0:
        print(f"Timed {n_clips} {sample_unit}s / {n_frames} frames "
              f"(skipped {min(warmup_batches, batch_i + 1)} warmup batches, "
              f"batch_size={args.batch_size})")
        print(f"Avg latency: {inf_total_time / n_clips * 1000:.2f} ms/{sample_unit}")
        print(f"FPS (frames): {n_frames / inf_total_time:.2f}")

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if utils.is_main_process():
        return _evaluate_hoi_predictions(preds, gts, subject_category_id, args)


@torch.no_grad()
def evaluate_hoi_with_text(model, postprocessors, data_loader, dataset_val, subject_category_id, device, args):
    model.eval()
    if os.environ.get('EVAL_PROFILE', '0') == '1':
        # Timing / memory numbers are only valid for a bare model on a single GPU.
        assert not isinstance(model, torch.nn.parallel.DistributedDataParallel), "EVAL_PROFILE=1: model must not be wrapped in DDP"
        assert utils.get_world_size() == 1, "EVAL_PROFILE=1 requires a single process (NPROC_PER_NODE=1)"
    model_for_text = model.module if hasattr(model, "module") else model

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    requires_encode_and_save = model_requires_encode_and_save(model_for_text)
    sample_unit = 'frame' if args.sample_mode == 'frame' else 'clip'

    if requires_encode_and_save:
        # Prepare the text embeddings
        if args.use_no_obj_token:
            obj_pred_names_sums = torch.tensor([[len(dataset_val.object_text) + 1, len(dataset_val.verb_text)]])
            flat_text = dataset_val.object_text + ['no objects'] + dataset_val.verb_text
        else:
            obj_pred_names_sums = torch.tensor([[len(dataset_val.object_text), len(dataset_val.verb_text)]])
            flat_text = dataset_val.object_text + dataset_val.verb_text
        flat_tokenized = model_for_text.transformer.tokenizer.batch_encode_plus(flat_text, padding="longest", return_tensors="pt").to(device)
            # tokenizer: dict_keys(['input_ids', 'attention_mask'])
            #            'input_ids' shape: [text_num, max_token_num]
            #            'attention_mask' shape: [text_num, max_token_num]
        encoded_flat_text = model_for_text.transformer.text_encoder(**flat_tokenized)
        text_memory = encoded_flat_text.pooler_output
        if args.fusion_type == "GLIP_attn":
            text_memory_resized = text_memory
        else:
            text_memory_resized = model_for_text.transformer.resizer(text_memory)
        text_memory_resized = text_memory_resized.unsqueeze(dim = 1).repeat(1, args.batch_size, 1)
        # text_attention_mask = torch.ones(text_memory_resized.shape[:2], device = device).bool()
        text_attention_mask = torch.zeros(text_memory_resized.shape[:2], device = device).bool()
        text = (text_attention_mask, text_memory_resized, obj_pred_names_sums)
        kwargs = {'text':text}
    else:
        kwargs = {}

    print("It is running evaluate_hoi_with_text......")

    preds = []
    gts = []
    print_freq = 500
    inf_total_time = 0
    # Only batches after the warmup are timed; a sample is a clip of max_length frames.
    warmup_batches = 30   # untimed forward passes (CUDA/cuDNN init, allocator warm-up); still used for the metrics
    n_frames = 0   # frames in the timed batches
    n_clips = 0    # clips in the timed batches
    use_cuda = torch.device(device).type == 'cuda'
    if use_cuda:
        # Peak-memory stats start from here: weights already on GPU are still counted,
        # but the text-encoding / earlier allocations' peaks are discarded.
        torch.cuda.reset_peak_memory_stats(device)
    for batch_i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # targets: tuple, len(tuple) = batch_size
        #          element in tuple: a dict, whose keys are ['orig_size', 'size', 'boxes', 'labels', 'id', 'hois']
                 
        samples = samples.to(device)
        # tensors: (batch_size*max_length, 3, H, W) -> one entry per frame
        is_timed = batch_i >= warmup_batches
        # Prepare kwargs:
        # This step must be done in the loop, due to the fact that last epoch may not have batch_size samples
        if requires_encode_and_save and args.batch_size != samples.tensors.shape[0]:
            text_memory_resized_short = text_memory_resized[: , :samples.tensors.shape[0]]
            text_attention_mask_short = text_attention_mask[: , :samples.tensors.shape[0]]
            text = (text_attention_mask_short, text_memory_resized_short, obj_pred_names_sums)
            kwargs = {'text': text}

        if batch_i == 0 and os.environ.get('EVAL_PROFILE', '0') == '1':
            # One-off, untimed profiling pass on the first batch (EVAL_PROFILE=1, eval only).
            n_total = sum(p.numel() for p in model_for_text.parameters())
            n_train = sum(p.numel() for p in model_for_text.parameters() if p.requires_grad)
            print(f"Params: total {n_total / 1e6:.2f} M, trainable {n_train / 1e6:.2f} M "
                  f"(frozen backbone is included in total)")
            # diagnostics for reading allocated memory: weights vs. activations, and input size
            print(f"Input tensor (first batch): {tuple(samples.tensors.shape)}")
            if use_cuda:
                print(f"Weights resident: {torch.cuda.memory_allocated(device) / 2**20:.0f} MiB; param dtypes: "
                      + ", ".join(f"{str(k).replace('torch.', '')} {v / 1e6:.1f} M" for k, v in
                                  {d: sum(q.numel() for q in model_for_text.parameters() if q.dtype == d)
                                   for d in {q.dtype for q in model_for_text.parameters()}}.items()))
            # FlopCounterMode only counts aten matmul/conv/sdpa-style ops: custom CUDA kernels
            # such as MSDeformAttn are excluded, so this is a lower bound.
            # FLOPs are for ONE batch (batch_size clips of max_length frames), counted as 2*MACs.
            from torch.utils.flop_counter import FlopCounterMode
            # enable_grad: FlopCounterMode's module tracker asserts on grad-less parameters under no_grad.
            with torch.enable_grad(), FlopCounterMode(display=False) as flop_counter:
                if requires_encode_and_save:
                    _cache = model(samples, encode_and_save=True, **kwargs)
                    model(samples, encode_and_save=False, memory_cache=_cache, **kwargs)
                else:
                    model(samples, text=_get_text_inputs_for_targets(targets, dataset_val),
                          prompt=getattr(data_loader.dataset, 'verb_prompt', {}))
            print(f"GFLOPs per {sample_unit} (aten ops only; {samples.tensors.shape[0]} frames in {len(targets)} {sample_unit}(s)): "
                  f"{flop_counter.get_total_flops() / 1e9 / len(targets):.2f}")
            if use_cuda:
                # the profiling pass must not leak into the reported peak memory; empty_cache also drops
                # the blocks it cached (grad-enabled activations), otherwise "reserved" is inflated
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        if use_cuda:
            # CUDA kernels are async: wait for the H2D copy so it is not billed to the model.
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        # Timed region runs under inference_mode (inputs were created outside it, so they are normal tensors;
        # the FLOPs profiling above needs autograd bookkeeping and therefore cannot run in inference_mode).
        with torch.inference_mode():
            if requires_encode_and_save:
                memory_cache = model(samples, encode_and_save=True, **kwargs)
                outputs = model(samples, encode_and_save=False, memory_cache=memory_cache, **kwargs)
            else:
                text = _get_text_inputs_for_targets(targets, dataset_val)
                # NOTE: change the way of preparing text inputs.
                prompt= getattr(data_loader.dataset, 'verb_prompt', {})
                kwargs = {'text': text,'prompt':prompt}
                outputs = model(samples, **kwargs)
            # outputs: a dict, whose keys are (['pred_obj_logits', 'pred_verb_logits',
            #                                'pred_sub_boxes', 'pred_obj_boxes', 'aux_outputs'])
            # orig_target_sizes shape [bs, 2]
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            if outputs['pred_verb_logits'].shape[2] == len(dataset_val.verb_text) + 1:
                outputs['pred_verb_logits'] = outputs['pred_verb_logits'][:,:,:-1]
            results = postprocessors['hoi'](outputs, orig_target_sizes)

        if use_cuda:
            # Wait for all queued kernels, otherwise perf_counter only measures kernel launch.
            torch.cuda.synchronize(device)
        if is_timed:
            inf_total_time += (time.perf_counter() - start_time)
            n_frames += samples.tensors.shape[0]
            n_clips += len(targets)
            if (batch_i + 1) % 300 == 0:
                print(f"[timed] {n_clips} {sample_unit}s: {inf_total_time / n_clips * 1000:.2f} ms/{sample_unit}, "
                      f"FPS {n_frames / inf_total_time:.2f} (frames)")
        
        # preds: merge predicted batch data
        # clone: results were produced under inference_mode; make them ordinary tensors for the evaluator
        results=[{k: v.detach().cpu().clone() for k, v in r.items() if torch.is_tensor(v)} for r in results]
        preds.extend(list(itertools.chain.from_iterable(utils.all_gather(results))))
        # For avoiding a runtime error, the copy is used
        # gts: merge ground truth batch data
        gts.extend(list(itertools.chain.from_iterable(utils.all_gather(copy.deepcopy(targets)))))

    if use_cuda:
        # allocated = tensors actually in use at peak; reserved = what the caching allocator holds
        # (closer to nvidia-smi). Both include model weights.
        print(f"Peak GPU memory: allocated {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved(device) / 2**20:.0f} MiB")
    if inf_total_time > 0:
        # latency is per clip (max_length frames per forward); FPS counts frames
        print(f"Timed {n_clips} {sample_unit}s / {n_frames} frames (skipped {min(warmup_batches, batch_i + 1)} warmup batches, "
              f"batch_size={args.batch_size})")
        print(f"Avg latency: {inf_total_time / n_clips * 1000:.2f} ms/{sample_unit}")
        print(f"FPS (frames): {n_frames / inf_total_time:.2f}")
    else:
        print(f"WARNING: fewer than {warmup_batches + 1} batches, nothing was timed")

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()

    return _evaluate_hoi_predictions(preds, gts, subject_category_id, args)


def _format_hoi_pairs(pred):
    pair_count = len(pred['sub_boxes'])
    ids = torch.arange(pair_count)
    return dict(
        pred,
        boxes=torch.cat((pred['sub_boxes'], pred['obj_boxes']), dim=0),
        labels=torch.cat((pred['sub_labels'], pred['obj_labels']), dim=0),
        sub_ids=ids,
        obj_ids=ids + pair_count,
    )


def _evaluate_hoi_predictions(preds, gts, subject_category_id, args):
    _, indices = np.unique([gt['id'] for gt in gts], return_index=True)
    indices = set(indices)
    if args.sample_mode == 'frame':
        frame_preds = [_format_hoi_pairs(pred) for index, pred in enumerate(preds) if index in indices]
        frame_gts = [gt for index, gt in enumerate(gts) if index in indices]
        print(f"Detection: totally {len(frame_preds)} items")
        return VidHOIEvaluator(frame_preds, frame_gts, subject_category_id, args).evaluate()

    preds_clip, gts_clip = [], []
    horizons = (1, 3, 5, 7)
    future_preds = {horizon: [] for horizon in horizons}
    future_gts = {horizon: [] for horizon in horizons}

    for index, (pred, gt) in enumerate(zip(preds, gts)):
        if index not in indices or len(gt['hois'][-1]) == 0:
            continue
        last_pred = _format_hoi_pairs({
            key: value.chunk(args.max_length, dim=0)[-1] for key, value in pred.items()
        })
        last_gt = {key: gt[key][-1] for key in ('boxes', 'labels', 'hois', 'file_names') if key in gt}
        preds_clip.append(last_pred)
        gts_clip.append(last_gt)

        if 'future' in gt and 'verb_scores_future' in pred:
            scores = dict(zip(horizons, pred['verb_scores_future'].chunk(len(horizons), dim=0)))
            for horizon, hois in zip(gt['future'], gt['hois_future']):
                future_preds[horizon].append(dict(last_pred, verb_scores=scores[horizon]))
                future_gts[horizon].append({'boxes': last_gt['boxes'], 'labels': last_gt['labels'], 'hois': hois})

    print(f"Detection: totally {len(preds_clip)} items")
    stats = VidHOIEvaluator(preds_clip, gts_clip, subject_category_id, args).evaluate()
    for horizon in horizons:
        if not future_preds[horizon]:
            print("No items in future ", horizon)
            continue
        print(f"future {horizon}: totally {len(future_preds[horizon])} items")
        evaluator = VidHOIEvaluator(future_preds[horizon], future_gts[horizon], subject_category_id, args)
        stats.update({f'{key}_f{horizon}': value for key, value in evaluator.evaluate().items()})
    return stats


def merge_batch_data(kwargs, 
                     use_no_obj_token, 
                     use_all_text_labels, 
                     negative_text_sampling = 0, 
                     sampling_stategy = None,
                     data_loader = None):
    '''
    This function merges the text data from all samples, which allows for different input text lengths.
    This creates more negative samples for each iteration.
    '''
    # Merge sub and obj labels
    targets = kwargs['targets']
    text = kwargs['text']
    obj_text_list = [obj_text for (obj_text, _) in text]
    verb_text_list = [verb_text for (_, verb_text) in text]
    obj_label_list = [t['obj_labels'] for t in targets]
    sub_label_list = [t['sub_labels'] for t in targets]
    verb_label_list = [t['verb_labels'] for t in targets]
    if use_all_text_labels:
        assert sum([len(i) - len(j) for i,j in zip(obj_text_list[:-1], obj_text_list[1:])]) == 0
        assert sum([len(i) - len(j) for i,j in zip(verb_text_list[:-1], verb_text_list[1:])]) == 0

    merged_obj_text, new_obj_label_list = merge_obj_text(obj_text_list, obj_label_list)
    merged_sub_text, new_sub_label_list = merge_obj_text(obj_text_list, sub_label_list)
    merged_verb_text, new_verb_label_list = merge_verb_text(verb_text_list, verb_label_list)
    assert sum([0 if i == j else 1 for i, j in zip(merged_obj_text, merged_sub_text)]) == 0

    # if len(merged_obj_text) != 0 and len(merged_verb_text) == 0:
    #     print(merged_obj_text, merged_verb_text, verb_label_list)

    ### Sample negative texts to reach the number of 'negative_text_sampling'.
    # This step should be completed before the addition of no_obj_token.
    sampling_stategy = (sampling_stategy, sampling_stategy) if '+' not in sampling_stategy else sampling_stategy.split('+')
    merged_obj_text, _ = sample_text(merged_list = merged_obj_text, 
                                  text_type = 'obj', 
                                  negative_text_sampling = int(negative_text_sampling * 2/3.), 
                                  data_loader = data_loader,
                                  obj_target = (new_sub_label_list, new_obj_label_list),
                                  sampling_stategy = sampling_stategy[0]) # 'freq' 'hard_mining'
    merged_verb_text, new_verb_label_list = sample_text(merged_list = merged_verb_text, 
                                  text_type = 'rel', 
                                  negative_text_sampling = negative_text_sampling - int(negative_text_sampling*2/3.), 
                                  data_loader = data_loader,
                                  verb_target = new_verb_label_list,
                                  sampling_stategy = sampling_stategy[1]) # 'freq'

    ### add no_obj_token at the end of 'merged_obj_text'
    if use_no_obj_token:
        merged_obj_text.append('no objects')
    
    kwargs['text'] = [(merged_obj_text, merged_verb_text)]
    for idx, t in enumerate(targets):
        t['obj_labels'] = new_obj_label_list[idx]
        t['sub_labels'] = new_sub_label_list[idx]
        t['verb_labels'] = new_verb_label_list[idx]
    kwargs['targets'] = targets

    return kwargs

def merge_obj_text(text_list, label_list):
    '''
    text_list: 
        extract from "targets": List of every sample's text list
    label_list: 
        extract from "targets": List of every sample's obj label tensor
    '''
    # get the text version of label_list
    text_label_lsit = []
    for cur_text, cur_label in zip(text_list, label_list):
        text_label_lsit.append([cur_text[l] for l in cur_label])
    # merge text
    merged_text = []
    for cur_text in text_list:
        for t in cur_text:
            if t not in merged_text:
                merged_text.append(t)
    # get new label_list
    new_label_list = []
    for cur_text_label in text_label_lsit:
        new_label_list.append(torch.tensor([merged_text.index(tl) for tl in cur_text_label], dtype=torch.int64, device = label_list[0].device))
    assert new_label_list[0].shape == label_list[0].shape

    return merged_text, new_label_list

def merge_verb_text(text_list, label_list):
    '''
    text_list: 
        extract from "targets": List of every sample's text list
    label_list: 
        extract from "targets": List of every sample's verb label tensor
    '''
    # get the text version of label_list
    text_label_list = []
    for cur_text, cur_label in zip(text_list, label_list):
        idx_tensor = torch.arange(0, cur_label.shape[1], device = cur_label.device)
        cur_text_label = []
        for label_tensor in cur_label:
            kept_mask = label_tensor == 1
            label_idx = idx_tensor[kept_mask]
            cur_text_label.append([cur_text[idx] for idx in label_idx])
        text_label_list.append(cur_text_label)
    # merge text
    merged_text = []
    for cur_text in text_list:
        for t in cur_text:
            if t not in merged_text:
                merged_text.append(t)
    # get new label_list
    new_label_list = []
    for cur_text_label in text_label_list:
        cur_label = []
        for ctl in cur_text_label:
            zero_tensor = torch.zeros((len(merged_text),), dtype=torch.float32, device = label_list[0].device)
            for cur_ctl in ctl:
                zero_tensor[merged_text.index(cur_ctl)] = 1
            cur_label.append(zero_tensor)
        if len(cur_text_label) > 0:
            new_label_list.append(torch.stack(cur_label, dim = 0))
        else:
            new_label_list.append(torch.zeros((0, len(merged_text)), dtype=torch.float32, device = label_list[0].device))
    
    return merged_text, new_label_list

def sample_text(merged_list, 
                text_type, 
                negative_text_sampling, 
                data_loader, 
                verb_target = None,
                obj_target = None,
                sampling_stategy = 'random'):
    """
    This function is implemented to sample texts to fill a list with a predefined length.
    
    merged_list: the merged text list
    text_type: in ['obj', 'rel']
    negative_text_sampling: the len of the text list after sampling
    data_loader: the dataloader which contains the full list of texts
    verb_target: if we are sample for verbs, we have to change its target format 
                 to match the predicted tensor and the target tensor 
    sampling_stategy: in ['random', 'frequency']
    """
    assert text_type in ['obj', 'rel']
    # If this batch does not have any positive triplet samples, hard_mining will degrade to frequency based sampling.
    if sampling_stategy == 'hard_mining':
        target = obj_target[0] if text_type == 'obj' else verb_target
        all_target = torch.cat(target, dim = 0)
        if all_target.shape[0] == 0:
            sampling_stategy = 'freq'

    if len(merged_list) >= negative_text_sampling:
        return merged_list, verb_target
    else:
        if sampling_stategy in ['random', 'freq']:
            full_text = data_loader.dataset.object_names if text_type == 'obj' else data_loader.dataset.relationship_names
            full_text_freq = data_loader.dataset.object_freq if text_type == 'obj' else data_loader.dataset.relationship_freq
            prob_cumsum = list(np.cumsum(list(full_text_freq.values())) / sum(list(full_text_freq.values())))
            while len(merged_list) < negative_text_sampling:
                if sampling_stategy == 'random':
                    random_t = choice(full_text)
                elif sampling_stategy == 'freq':
                    random_p = uniform(0,1)
                    for i,j in enumerate(prob_cumsum):
                        if random_p <= j:
                            random_t = full_text[i]
                            break
                if random_t not in merged_list:
                    merged_list.append(random_t)
        elif sampling_stategy == 'hard_mining':
            ### Calculate global similarity between the merged list (query list) with the feature sequence
            text_seq, feature_seq = data_loader.dataset.obj_feature if text_type == 'obj' else data_loader.dataset.rel_feature
            device = obj_target[0][0].device if text_type == 'obj' else verb_target[0].device
            feature_seq = feature_seq.to(feature_seq)
            merged_list_feature = torch.stack([feature_seq[text_seq.index(i)] for i in merged_list], dim = 0)
            ## Distance metric 1: Cosine sim
            merged_text_1 = F.normalize(merged_list_feature, p=2, dim=-1)
            feature_seq_2 = F.normalize(feature_seq, p=2, dim=-1)
            merged_sim = torch.einsum('ab,cb->ac', merged_text_1, feature_seq_2)
            ## Distance metric 2: Euclidean sim, CPU out of memory
            # seq_len, text_dim = feature_seq.shape
            # merged_len, text_dim = merged_list_feature.shape
            # merged_text_1 = merged_list_feature.unsqueeze(dim = 1).expand(merged_len, seq_len, text_dim).reshape(-1, text_dim)
            # feature_seq_2 = feature_seq.unsqueeze(dim = 0).expand(merged_len, seq_len, text_dim).reshape(-1, text_dim)
            # merged_sim = F.pairwise_distance(merged_text_1, feature_seq_2, p = 2).view(merged_len, seq_len)
            # merged_sim = merged_sim.max(-1)[0].unsqueeze(dim = -1) - merged_sim
            ## Distance metric 2: Euclidean sim using 'for' operation
            # seq_len, text_dim = feature_seq.shape
            # merged_len, text_dim = merged_list_feature.shape
            # merged_sim = []
            # start_t = time.time()
            # for mlf in merged_list_feature:
            #     mlf_1 = mlf.unsqueeze(dim = 0).expand_as(feature_seq)
            #     merged_sim.append(F.pairwise_distance(mlf_1, feature_seq, p=2))
            # merged_sim = torch.stack(merged_sim, dim = 0)
            # merged_sim = merged_sim.max(-1)[0].unsqueeze(dim = -1) - merged_sim
            # print(time.time() - start_t)
            ## Distance metric 2: Euclidean sim using 'cdist' operation
            # seq_len, text_dim = feature_seq.shape
            # merged_len, text_dim = merged_list_feature.shape
            # # start_t = time.time()
            # merged_sim = torch.cdist(merged_list_feature, feature_seq, p=2) # 0.2 second for one batch
            # merged_sim = merged_sim.max(-1)[0].unsqueeze(dim = -1) - merged_sim
            # # print(time.time() - start_t)
            
            ### Aggregate similarity for the merged list (query list)
            if text_type == 'obj':
                sub_obj_t = torch.cat(obj_target[0] + obj_target[1], dim = 0)
                query_sim = merged_sim[sub_obj_t]
            elif text_type == 'rel':
                verb_t = torch.cat(verb_target, dim = 0)
                query_sim = torch.stack([merged_sim[vt.bool()].sum(dim = 0) for vt in torch.cat(verb_target, dim = 0)])
            query_sim = query_sim / query_sim.max(-1)[0].unsqueeze(-1)
            # Since we have made sure that we have more than 1 triplet if performing hard mining,
            # we do not need to ensure the query.shape[0] to be >=1.
            query_sim = query_sim.sum(dim = 0) # sum over all queries, making it [seq_len,]

            ### sample via ranking
            sorted_q_v, sorted_q_ind = torch.sort(query_sim, dim = 0, descending = True)
            # print(sorted_q_v[0:10000:100], sorted_q_v[0:10000:1000], sorted_q_v[0:-1:10000])
            sorted_flag = 0
            while len(merged_list) < negative_text_sampling:
                if text_seq[sorted_q_ind[sorted_flag]] not in merged_list:
                    merged_list.append(text_seq[sorted_q_ind[sorted_flag]])
                sorted_flag += 1

        assert len(merged_list) == negative_text_sampling
    
    if text_type == 'rel':
        assert verb_target is not None
        new_verb_target = []
        padded_zeros_len = negative_text_sampling - verb_target[0].shape[-1]
        for verb_t in verb_target:
            padded_zero_tensor = torch.zeros((len(verb_t), padded_zeros_len), 
                                             dtype=torch.float32, 
                                             device = verb_t.device)
            new_verb_target.append(torch.cat((verb_t, padded_zero_tensor), dim = -1))
        return merged_list, new_verb_target
    else:
        return merged_list, verb_target

if __name__=="__main__":
    None
