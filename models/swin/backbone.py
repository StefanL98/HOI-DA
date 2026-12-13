# ------------------------------------------------------------------------
# RLIPv2: Fast Scaling of Relational Language-Image Pre-training
# Copyright (c) Alibaba Group. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# QAHOI
# Copyright (c) 2021 Junwen Chen. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Backbone modules.
"""
from collections import OrderedDict
import os

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.resnet import ResNet, Bottleneck
from typing import Dict, List

from util.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding
from .swin_transformer import SwinTransformer


_SWIN_OFFICIAL_CKPT_URLS = {
    "tiny_224": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth",
    "small_224": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth",
    "base_224": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth",
    "base_384": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384.pth",
    "large_224": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth",
    "large_384": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window12_384_22k.pth",
}


def _infer_swin_official_key(backbone_name: str) -> str:
    if "large" in backbone_name:
        return "large_384" if "384" in backbone_name else "large_224"
    if "base" in backbone_name:
        return "base_384" if "384" in backbone_name else "base_224"
    if "small" in backbone_name:
        return "small_224"
    return "tiny_224"


def _resolve_swin_pretrained(pretrained: str, backbone_name: str) -> str:
    if not isinstance(pretrained, str):
        return pretrained
    pretrained = pretrained.strip()
    if pretrained == "":
        return pretrained
    if pretrained.startswith("http://") or pretrained.startswith("https://"):
        ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        filename = os.path.basename(pretrained.split("?", 1)[0])
        local_ckpt = os.path.join(ckpt_dir, filename)
        if not os.path.exists(local_ckpt):
            print(f"Downloading Swin checkpoint: {pretrained}")
            torch.hub.download_url_to_file(pretrained, local_ckpt, progress=True)
        else:
            print(f"Using cached Swin checkpoint: {local_ckpt}")
        return local_ckpt

    lowered = pretrained.lower()
    if lowered in {"official", "auto"} or lowered.startswith("official:"):
        if lowered.startswith("official:"):
            key = lowered.split(":", 1)[1]
            if key not in _SWIN_OFFICIAL_CKPT_URLS:
                raise ValueError(f"Unknown official Swin checkpoint key: {key}")
        else:
            key = _infer_swin_official_key(backbone_name.lower())
        url = _SWIN_OFFICIAL_CKPT_URLS[key]
        ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        local_ckpt = os.path.join(ckpt_dir, os.path.basename(url))
        if not os.path.exists(local_ckpt):
            print(f"Downloading official Swin checkpoint: {url}")
            torch.hub.download_url_to_file(url, local_ckpt, progress=True)
        else:
            print(f"Using cached official Swin checkpoint: {local_ckpt}")
        return local_ckpt
    return pretrained


class FrozenBatchNorm2d(torch.nn.Module):
    def __init__(self, n, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = self.eps
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, backbone_name: str, num_feature_levels: int, pretrained=""):
        super().__init__()
        if "swin" in backbone_name:
            for name, parameter in backbone.named_parameters():
                if 'absolute_pos_embed' in name or 'relative_position_bias_table' in name or 'norm' in name:
                    parameter.requires_grad_(False)
            print("load pretrained model...")
            pretrained = _resolve_swin_pretrained(pretrained, backbone_name)
            if pretrained != "":
                backbone.init_weights(pretrained)
            self.strides = [8, 16, 32][-num_feature_levels:]
            self.body = backbone
            self.num_channels = [192, 384, 768][-num_feature_levels:]
            if "base" in backbone_name:
                self.num_channels = [256, 512, 1024][-num_feature_levels:]
            if "large" in backbone_name:
                self.num_channels = [384, 768, 1536][-num_feature_levels:]
        else:
            if num_feature_levels > 1:
                return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
                self.strides = [8, 16, 32]
                self.num_channels = [512, 1024, 2048]
            else:
                return_layers = {'layer4': "0"}
                self.strides = [32]
                self.num_channels = [2048]
            self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, backbone_name: str, num_feature_levels: int, pretrained=None, use_checkpoint=False, dilation=False, args = None):
        if "swin" in backbone_name:
            out_ind = [1, 2, 3][-num_feature_levels:]
            if 'small' in backbone_name:
                backbone = SwinTransformer(
                    depths=[2, 2, 18, 2],
                    out_indices=out_ind,
                    use_checkpoint=use_checkpoint,
                    drop_path_rate = args.drop_path_rate,
                )
            elif 'base' in backbone_name:
                if "384" in backbone_name:
                    backbone = SwinTransformer(
                        pretrain_img_size=384, 
                        depths=[2, 2, 18, 2], 
                        embed_dim=128, 
                        num_heads=[4, 8, 16, 32], 
                        out_indices=out_ind, 
                        window_size=12, 
                        use_checkpoint=use_checkpoint,
                        drop_path_rate = args.drop_path_rate,
                    )
                else:
                    backbone = SwinTransformer(
                        depths=[2, 2, 18, 2], 
                        embed_dim=128, 
                        num_heads=[4, 8, 16, 32], 
                        out_indices=out_ind, 
                        use_checkpoint=use_checkpoint,
                        drop_path_rate = args.drop_path_rate,
                    )
            elif 'large' in backbone_name:
                if "384" in backbone_name:
                    backbone = SwinTransformer(
                        pretrain_img_size=384, 
                        depths=[2, 2, 18, 2], 
                        embed_dim=192, 
                        num_heads=[6, 12, 24, 48], 
                        out_indices=out_ind, 
                        window_size=12, 
                        use_checkpoint=use_checkpoint,
                        drop_path_rate = args.drop_path_rate,
                    )
                else:
                    backbone = SwinTransformer(
                        depths=[2, 2, 18, 2], 
                        embed_dim=192, 
                        num_heads=[6, 12, 24, 48], 
                        out_indices=out_ind, 
                        use_checkpoint=use_checkpoint,
                        drop_path_rate = args.drop_path_rate,
                    )
            else:
                backbone = SwinTransformer(
                    depths=[2, 2, 6, 2], 
                    out_indices=out_ind, 
                    use_checkpoint=use_checkpoint,
                    drop_path_rate = args.drop_path_rate,
                )
        else:
            norm_layer = FrozenBatchNorm2d
            backbone = getattr(torchvision.models, backbone_name)(
                replace_stride_with_dilation=[False, False, dilation],
                pretrained=is_main_process(), norm_layer=norm_layer)
            assert backbone_name not in ('resnet18', 'resnet34'), "number of channels are hard coded"
        super().__init__(backbone, backbone_name, num_feature_levels, pretrained)
        if dilation:
            self.strides[-1] = self.strides[-1] // 2


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.strides = backbone.strides
        self.num_channels = backbone.num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in sorted(xs.items()):
            out.append(x)

        # position encoding
        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


def build_backbone(args):
    position_embedding = build_position_encoding(args)
    backbone = Backbone(
        backbone_name=args.backbone, 
        num_feature_levels=args.num_feature_levels, 
        pretrained=args.pretrained_swin,
        use_checkpoint=args.use_checkpoint,
        dilation=args.dilation,
        args = args)
    model = Joiner(backbone, position_embedding)
    return model
