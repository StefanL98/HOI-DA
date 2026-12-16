# ------------------------------------------------------------------------
# RLIPv2: Fast Scaling of Relational Language-Image Pre-training
# Copyright (c) Alibaba Group. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------------------------------
# Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
# ------------------------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import warnings
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_

from ..functions import MSDeformAttnFunction


def _is_power_of_2(n):
    if (not isinstance(n, int)) or (n < 0):
        raise ValueError("invalid input for _is_power_of_2: {} (type: {})".format(n, type(n)))
    return (n & (n-1) == 0) and n != 0


class MSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        r"""
        Multi-Scale Deformable Attention Module
        :param d_model      hidden dimension
        :param n_levels     number of feature levels
        :param n_heads      number of attention heads
        :param n_points     number of sampling points per attention head per feature level
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads, but got {} and {}'.format(d_model, n_heads))
        _d_per_head = d_model // n_heads
        # you'd better set _d_per_head to a power of 2 which is more efficient in our CUDA implementation
        if not _is_power_of_2(_d_per_head):
            warnings.warn("You'd better set d_model in MSDeformAttn to make the dimension of each attention head a power of 2 "
                          "which is more efficient in our CUDA implementation.")

        self.im2col_step = 64

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    def forward(self, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask=None):
        r"""
        :param query                       (N, Length_{query}, C)
        :param reference_points            (N, Length_{query}, n_levels, 2), range in [0, 1], top-left (0,0), bottom-right (1, 1), including padding area
                                        or (N, Length_{query}, n_levels, 4), add additional (w, h) to form reference boxes
        :param input_flatten               (N, \sum_{l=0}^{L-1} H_l \cdot W_l, C)
        :param input_spatial_shapes        (n_levels, 2), [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
        :param input_level_start_index     (n_levels, ), [0, H_0*W_0, H_0*W_0+H_1*W_1, H_0*W_0+H_1*W_1+H_2*W_2, ..., H_0*W_0+H_1*W_1+...+H_{L-1}*W_{L-1}]
        :param input_padding_mask          (N, \sum_{l=0}^{L-1} H_l \cdot W_l), True for padding elements, False for non-padding elements

        :return output                     (N, Length_{query}, C)
        """
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum() == Len_in

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))   #[bs, num_query, num_heads, -1(32)]
        value = value.view(N, Len_in, self.n_heads, self.d_model // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(N, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(N, Len_q, self.n_heads, self.n_levels, self.n_points)
        # N, Len_q, n_heads, n_levels, n_points, 2
        if reference_points.shape[-1] == 2:   # [bs, num_queries, num_levels, 2]
            offset_normalizer = torch.stack([input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)   #[n_levels, 2]
            sampling_locations = reference_points[:, :, None, :, None, :] \
                                 + sampling_offsets / offset_normalizer[None, None, None, :, None, :]   # [bs, num_queries, n_heads, n_levels, n_points, 2]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                                 + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
        else:
            raise ValueError(
                'Last dim of reference_points must be 2 or 4, but get {} instead.'.format(reference_points.shape[-1]))
        output = MSDeformAttnFunction.apply(
            value, input_spatial_shapes, input_level_start_index, sampling_locations, attention_weights, self.im2col_step)
        output = self.output_proj(output)
        return output



class TemporalMSDeformAttn(nn.Module):

    def __init__(self, d_model=256, n_levels=4, t_window=5, n_heads=8, n_curr_points=4,
                 n_temporal_points=2, dec_instance_aware_att=True):
        """
        Multi-Scale Deformable Attention Module
        :param d_model          hidden dimension
        :param n_levels         number of feature levels
        :param n_heads          number of attention heads
        :param n_curr_points    number of sampling points per attention head per feature level from
                                each query corresponding frame
        :param n_temporal_points    number of sampling points per attention head per feature level
                                    from temporal frames
        """

        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                'd_model must be divisible by n_heads, but got {} and {}'.format(d_model, n_heads))
        _d_per_head = d_model // n_heads
        if not _is_power_of_2(_d_per_head):
            warnings.warn(
                "You'd better set d_model in MSDeformAttn to make the dimension of each attention head a power of 2 "
                "which is more efficient in our CUDA implementation.")
        # Chunk size used by the CUDA kernel (to save GPU memory)
        self.im2col_step = 64
        self.d_model = d_model
        #self.n_frames = n_frames
        self.n_levels = n_levels
        self.t_window = t_window
        self.n_heads = n_heads
        self.n_curr_points = n_curr_points
        self.n_temporal_points = n_temporal_points
        self.dec_instance_aware_att = dec_instance_aware_att    
        
        # sampling offsets for the current frame
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_curr_points * 2)
        self.temporal_sampling_offsets = nn.Linear(d_model, n_heads * n_levels * t_window * n_temporal_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_curr_points)
        self.temporal_attention_weights = nn.Linear(d_model,
                                                    n_heads * n_levels * t_window * n_temporal_points)
        
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.)
        # sampling offset initialized weight to 0, so at initial iterations the bias is the only that matters at all
        constant_(self.temporal_sampling_offsets.weight.data, 0.)

        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)

        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0])

        # curr_frame init
        curr_grid_init = grid_init.view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels,
                                                                      self.n_curr_points, 1)
        for i in range(self.n_curr_points):
            curr_grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(curr_grid_init.reshape(-1))

        # temporal init
        temporal_grid_init = grid_init.view(self.n_heads, 1, 1, 1, 2).repeat(1, self.n_levels,
                                                                             self.t_window,
                                                                             self.n_temporal_points,
                                                                             1)

        for i in range(self.n_temporal_points):
            temporal_grid_init[:, :, :, i, :] *= i + 1

        with torch.no_grad():
            self.temporal_sampling_offsets.bias = nn.Parameter(temporal_grid_init.reshape(-1))

        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        constant_(self.temporal_attention_weights.weight.data, 0.)
        constant_(self.temporal_attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    # Computes current/temporal sampling offsets and attention weights,
    # which are treated different for the encoder and decoder later on
    def _compute_deformable_attention(self, query, input_flatten):
        T, Bs, Len_q, _ = query.shape
        T, Bs, Len_in, _ = input_flatten.shape

        value = self.value_proj(input_flatten)
        value = value.view(T, Bs, Len_in, self.n_heads, self.d_model // self.n_heads)  # [t, bs, num_query, num_heads, -1(32)]
        
        # Match the interface of the CUDA kernel (MSDeformAttn), which treats the feature levels as a 1-D list
        temporal_sampling_offsets = self.temporal_sampling_offsets(query).view(T, Bs, Len_q, self.n_heads, self.t_window*self.n_levels, self.n_temporal_points, 2) # [T,Bs, num_query, num_heads, twindow*num_levels, num_temporal_points, 2]
        curr_frame_sampling_offsets = self.sampling_offsets(query).view(T, Bs, Len_q, self.n_heads, self.n_levels, self.n_curr_points, 2)                                                                       
        
        # compute the temporal attention weights
        temporal_attention_weights = self.temporal_attention_weights(query).view(T, Bs, 
            Len_q, self.n_heads, self.t_window * self.n_levels * self.n_temporal_points)
        # attention weights for the current frame: computed and flattened the same way
        curr_frame_attention_weights = self.attention_weights(query).view(T, Bs, Len_q, self.n_heads, self.n_levels * self.n_curr_points)

        attention_weights = torch.cat([curr_frame_attention_weights, temporal_attention_weights], dim=-1)
        attention_weights = F.softmax(attention_weights, -1)

        attention_weights_curr = attention_weights[..., :self.n_levels * self.n_curr_points].view(T, Bs, Len_q, self.n_heads, self.n_levels, self.n_curr_points).contiguous()
        attention_weights_temporal = attention_weights[..., self.n_levels * self.n_curr_points:].view(T, Bs, Len_q, self.n_heads,
                                                        self.t_window * self.n_levels, self.n_temporal_points).contiguous()
        
        return value, curr_frame_sampling_offsets, temporal_sampling_offsets, attention_weights_curr, attention_weights_temporal

    def forward(self, query, reference_points, input_flatten, spatial_shapes,
                level_start_index, temporal_offsets, padding_mask=None, dec=True):
        r"""
        :param query                       (N, Length_{query}, C)
        :param reference_points            (N, Length_{query}, n_levels, 2), range in [0, 1], top-left (0,0), bottom-right (1, 1), including padding area
                                        or (N, Length_{query}, n_levels, 4), add additional (w, h) to form reference boxes
        :param input_flatten               (N, \sum_{l=0}^{L-1} H_l \cdot W_l, C)
        :param input_spatial_shapes[0]        (n_levels, 2), [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
        :param input_spatial_shapes[1]        (n_levels * self.t_window, 2),

        :param input_level_start_index[0]     (n_levels, ), [0, H_0*W_0, H_0*W_0+H_1*W_1, H_0*W_0+H_1*W_1+H_2*W_2, ..., H_0*W_0+H_1*W_1+...+H_{L-1}*W_{L-1}]
        :param input_level_start_index[1]     (n_levels * self.t_window, )

        :param temporal_offsets          (N, ), True for padding elements, False for non-padding elements

        :return output                     (N, Length_{query}, C)
        """
        output = []
        curr_spatial_shapes, temporal_spatial_shapes = spatial_shapes    # [num_levels, 2], [num_levels * t_window, 2]
        curr_level_start_index, temporal_level_start_index = level_start_index  # [n_levels], [n_levels * t_window] 
        T = query.shape[0]   #(T, num_preds, C)
        #, Bs,Len_in, _ = input_flatten.shape  #(T, sum_L(H*W), C)
        #assert reference_points.shape[-1] == 2  #[T, num_preds, num_levels, 2]
    
        value, curr_frame_sampling_offsets, temporal_sampling_offsets, attention_weights_curr, \
            attention_weights_temporal = self._compute_deformable_attention(query, input_flatten)
        #if padding_mask is not None:
        #    value = value.masked_fill(padding_mask[..., None], float(0))
        
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [curr_spatial_shapes[..., 1], curr_spatial_shapes[..., 0]], -1)
            temporal_offsets_normalizer = offset_normalizer.repeat(self.t_window, 1)   # [t_window*num_levels, 2]

            for t in range(T):
                #current_frame_values = value[t][None]   #(1, sum(H*W), C) 1 for bs
                current_frame_values = value[t]   #[bs, sum(hw), C]
                assert current_frame_values.ndim == 4, f'current_frame_values.ndim should be 4, but got {current_frame_values.ndim}' 
                sampling_locations = reference_points[t][:, :, None, :, None] \
                    + curr_frame_sampling_offsets[t] / offset_normalizer[None, None, None, :, None, :]   # [Bs, num_queries, num_heads, num_levels, num_points, 2]
                output_curr = MSDeformAttnFunction.apply(
                    current_frame_values, curr_spatial_shapes, curr_level_start_index,
                    sampling_locations, attention_weights_curr[t], self.im2col_step)  # (1, num_preds, C)


                temporal_frames = temporal_offsets[t] + t
                temporal_frames_values = value[temporal_frames].transpose(0, 1).flatten(1, 2)  # [Bs, T*sum_L(HW), num_heads, C]
                
                if dec: #decoder
                    if self.dec_instance_aware_att:
                        temporal_ref_points = reference_points[temporal_frames].permute(1,2,0,3,4).flatten(2, 3)[:, :, None, :, None]
                    else:
                        temporal_ref_points = reference_points[t].repeat(1, self.t_window, 1)[:, :, None, :, None]
                else: #encoder
                    temporal_ref_points = reference_points[t, :, :, 0][:, :, None, None, None]   #[Bs, sum(HW), num_heads, num_levels, num_points, 2]Use the same normalizer(level0) for other frames, so only need level0 ref points
                
                temporal_sampling_locations = temporal_ref_points \
                    + temporal_sampling_offsets[t] / temporal_offsets_normalizer[None, None, None, :, None, :]
                output_temporal = MSDeformAttnFunction.apply(
                    temporal_frames_values, temporal_spatial_shapes, temporal_level_start_index, 
                    temporal_sampling_locations, attention_weights_temporal[t], self.im2col_step)

                frame_output = output_curr + output_temporal
                output.append(frame_output)
        
        elif reference_points.shape[-1] == 4:
            assert dec, "This mode only for decoder"
            for t in range(T):
                #current_frame_values = value[t][None]   #(1, sum(H*W), C) 1 for bs
                current_frame_values = value[t]   #[bs, sum(hw), C]
                assert current_frame_values.ndim == 4, f'current_frame_values.ndim should be 4, but got {current_frame_values.ndim}' 
                sampling_locations = reference_points[t][:, :, None, :, None, :2] \
                    + (curr_frame_sampling_offsets[t] / self.n_curr_points) * reference_points[t][:, :, None, :, None, 2:] * 0.5   # [Bs, num_queries, num_heads, num_levels, num_points, 2]
                output_curr = MSDeformAttnFunction.apply(
                    current_frame_values, curr_spatial_shapes, curr_level_start_index,
                    sampling_locations, attention_weights_curr[t], self.im2col_step)  # (1, num_preds, C)


                temporal_frames = temporal_offsets[t] + t
                temporal_frames_values = value[temporal_frames].transpose(0, 1).flatten(1, 2)  # [Bs, T*sum_L(HW), num_heads, C]
                
                if dec: #decoder
                    if self.dec_instance_aware_att:
                        temporal_ref_points = reference_points[temporal_frames].permute(1,2,0,3,4).flatten(2, 3)[:, :, None, :, None]
                    else:
                        temporal_ref_points = reference_points[t].repeat(1, 1, self.t_window, 1)[:, :, None, :, None]
                else: #encoder
                    temporal_ref_points = reference_points[t, :, :, 0][:, :, None, None, None]   #Use the same normalizer(level0) for other frames, so only need level0 ref points
                
                temporal_sampling_locations = temporal_ref_points[..., :2] \
                                    + (temporal_sampling_offsets[t] / self.n_temporal_points) * temporal_ref_points[..., 2:] * 0.5
                output_temporal = MSDeformAttnFunction.apply(
                    temporal_frames_values, temporal_spatial_shapes, temporal_level_start_index, 
                    temporal_sampling_locations, attention_weights_temporal[t], self.im2col_step)

                frame_output = output_curr + output_temporal
                output.append(frame_output)
            current_frame_values = value[t]
        else:
            raise ValueError('Last dim of reference_points must be 2 or 4, but get {} instead.'.format(reference_points.shape[-1]))
    
        output = torch.stack(output, dim=0)
        output = self.output_proj(output)
        return output
