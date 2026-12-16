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
Various positional encodings for the transformer.
"""
import math
import torch
from torch import nn

from util.misc import NestedTensor


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        assert mask is not None
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class PositionEmbeddingLearned(nn.Module):
    """
    Absolute pos embedding, learned.
    """
    def __init__(self, num_pos_feats=256):
        super().__init__()
        self.row_embed = nn.Embedding(50, num_pos_feats)
        self.col_embed = nn.Embedding(50, num_pos_feats)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.row_embed.weight)
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        h, w = x.shape[-2:]
        i = torch.arange(w, device=x.device)
        j = torch.arange(h, device=x.device)
        x_emb = self.col_embed(i)
        y_emb = self.row_embed(j)
        pos = torch.cat([
            x_emb.unsqueeze(0).repeat(h, 1, 1),
            y_emb.unsqueeze(1).repeat(1, w, 1),
        ], dim=-1).permute(2, 0, 1).unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return pos

class PositionEmbeddingSine_Clip(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """
    def __init__(self, hidden_dim=384, num_frames = 6, temperature=10000, normalize=False, scale=None, embed_method='divided_st'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.normalize = normalize
        self.num_frames = num_frames
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale
        self.embed_method=embed_method
        print(f"Use {self.embed_method} embedding method")

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        n,h,w = mask.shape
        assert mask is not None
        not_mask = ~mask
        not_mask= not_mask.reshape(n//self.num_frames, self.num_frames,h,w)  # [b*h*w, num_frames]
        
        if self.embed_method == 'divided_st':
            pos_embed= self.calculate_sine_embed(not_mask, dim=[2,3], device=x.device)
            time_embed= self.calculate_sine_embed(not_mask, dim=[1], device=x.device) 
            pos = (pos_embed + time_embed).permute(0, 1, 4, 2, 3)
            
        elif self.embed_method == 'divided_axis':
            pos_y_embed= self.calculate_sine_embed(not_mask, dim=[2], device=x.device)
            pos_x_embed= self.calculate_sine_embed(not_mask, dim=[3], device=x.device)
            time_embed= self.calculate_sine_embed(not_mask, dim=[1], device=x.device) 
            pos = (pos_y_embed + pos_x_embed + time_embed).permute(0, 1, 4, 2, 3)
            
        elif self.embed_method == 'joint':
            pos= self.calculate_sine_embed(not_mask, dim=[1,2,3], device=x.device).permute(0, 1, 4, 2, 3)
        
        else:
            raise ValueError(f"not supported {self.embed_method}")
        
        return pos

    
    def calculate_sine_embed(self, not_mask, dim, device):
        N_dim = len(dim)
        assert self.hidden_dim % N_dim == 0, "hidden_dim should be divisible by mask dimensions"
        self.num_pos_feats = self.hidden_dim // N_dim
        
        embed, pos= [None] * N_dim, [None] * N_dim
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device= device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        eps = 1e-6
        for i,d in enumerate(dim):
            embed[i] = not_mask.cumsum(d, dtype=torch.float32)
            if self.normalize:
                idx = [slice(None)] * not_mask.ndim
                idx[d]=-1
                embed[i] = embed[i] / (embed[i][tuple(idx)].unsqueeze(d) + eps) * self.scale
            pos[i]= embed[i][..., None] / dim_t
            pos[i] = torch.stack((pos[i][..., 0::2].sin(), pos[i][..., 1::2].cos()), dim=-1).flatten(-2)
        pos_embed = torch.cat(pos, dim=-1)
        
        return pos_embed


def build_position_encoding(args):
    position_type = getattr(args, "position_embedding", "sine")
    if args.sample_mode == 'frame':   #image-based
        N_steps = args.hidden_dim // 2
        if position_type in ('v2', 'sine'):
            # TODO find a better way of exposing other arguments
            position_embedding = PositionEmbeddingSine(N_steps, normalize=True)
        elif position_type in ('v3', 'learned'):
            position_embedding = PositionEmbeddingLearned(N_steps)
        else:
            raise ValueError(f"not supported {position_type}")
    
    else:
        if position_type in ('v2', 'sine'):
            # TODO find a better way of exposing other arguments
            position_embedding = PositionEmbeddingSine_Clip(args.hidden_dim, num_frames = args.max_length, normalize=True)
        else:
            raise ValueError(f"not supported {position_type}")
    return position_embedding
