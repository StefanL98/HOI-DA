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
DETR Transformer class.

Copy-paste from torch.nn.Transformer with modifications:
    * positional encodings are passed in MHattention
    * extra LN at the end of encoder is removed
    * decoder returns a stack of activations from all decoding layers
"""
import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from .dab_deformable.deformable_transformer import RLIP_ParSeDABDeformableTransformer_v2


class SepTransformerv2(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, num_frames=6, num_horizons=4, num_queries=100,
                 activation="relu", normalize_before=False, anticipation=False,
                 use_task_query_embedding=False, use_horizon_query_embedding=False,
                 task_query_embed_scale=1.0, horizon_query_embed_scale=1.0,
                 anticipation_temporal_summary=True,
                 text_guided_decoder=True, text_guided_decoder_scale=1.0,
                 return_intermediate_dec=False):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.anticipation=anticipation
        self.num_horizons=num_horizons
        self.active_horizons=num_horizons
        self.num_frames=num_frames
        self.num_queries=num_queries    
        self.num_queries_per_frame = self.num_queries // self.num_frames
        assert self.num_queries % self.num_frames ==0, "num_queries should be divisible by num_frames"

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        # Human-Object decoder layer
        ho_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        ho_decoder_norm = nn.LayerNorm(d_model)
        self.ho_decoder = TransformerDecoder(ho_decoder_layer, num_decoder_layers, ho_decoder_norm,
                                          return_intermediate=return_intermediate_dec)
        # Interaction decoder layer
        verb_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        verb_decoder_norm = nn.LayerNorm(d_model)
        self.verb_decoder = TransformerDecoder(verb_decoder_layer, num_decoder_layers, verb_decoder_norm,
                                          return_intermediate=return_intermediate_dec)
        if anticipation:
            anticipation_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
            anticipation_decoder_norm = nn.LayerNorm(d_model)
            self.anticipation_decoder = TransformerDecoder(anticipation_decoder_layer, num_decoder_layers, anticipation_decoder_norm,
                                          return_intermediate=return_intermediate_dec)
            self.anticipation_temporal_summary = anticipation_temporal_summary
            self.anticipation_query_embed = nn.Embedding(num_horizons*self.num_queries_per_frame, d_model)
            if self.anticipation_temporal_summary:
                # Build future queries from an explicit summary over the observed clip.
                self.anticipation_temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
                self.anticipation_temporal_norm = nn.LayerNorm(d_model)
            #self.anticipation_embed = nn.Embedding(4, d_model)

        self._reset_parameters()

        
        self.use_horizon_query_embedding = use_horizon_query_embedding
        self.horizon_query_embed_scale = horizon_query_embed_scale
        self.text_guided_decoder = text_guided_decoder
        self.text_guided_decoder_scale = text_guided_decoder_scale
        if self.text_guided_decoder:
            self.text_guidance_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
            self.text_guidance_norm = nn.LayerNorm(d_model)
        if not self.anticipation:
            self.anticipation_temporal_summary = False
        if self.use_task_query_embedding:
            # index 0: detection/interaction task, index 1: anticipation task
            self.task_embed = nn.Embedding(2, d_model)
        if self.use_horizon_query_embedding:
            # index 0..3 correspond to future horizons [1, 3, 5, 7]
            self.horizon_embed = nn.Embedding(4, d_model)

        # learned tgt
        # self.tgt_embed = nn.Embedding(num_queries, hidden_dim)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _apply_text_guidance(self, query_embed, text_guidance_memory=None, text_guidance_mask=None):
        if not self.text_guided_decoder or text_guidance_memory is None:
            return query_embed
        guided_query, _ = self.text_guidance_attn(
            query_embed,
            text_guidance_memory,
            text_guidance_memory,
            key_padding_mask=text_guidance_mask,
            need_weights=False,
        )
        return self.text_guidance_norm(query_embed + self.text_guided_decoder_scale * guided_query)

    def _build_anticipation_query_embed(
        self,
        verb_decoder_out,
        bs,
        c,
        num_queries_per_frame=None,
        text_guidance_memory=None,
        text_guidance_mask=None,
        anticipation_query_embed = None,
    ):
        #verb_history = verb_decoder_out[-1].view(bs, self.num_frames, self.num_queries_per_frame, c)
        n_h = self.active_horizons
        verb_history = verb_decoder_out.view(bs, self.num_frames, self.num_queries_per_frame, c)
        last_state = verb_history[:, -1]
        #anticipation_query_embed = last_state.unsqueeze(1).repeat(1, 4, 1, 1)
        if self.use_task_query_embedding:
            ant_task_embed = self.task_embed.weight[1].view(1, 1, 1, -1)
            anticipation_query_embed = anticipation_query_embed + ant_task_embed
        if self.use_horizon_query_embedding:
            horizon_bias = self.horizon_embed.weight[:n_h].view(1, n_h, 1, -1)
            anticipation_query_embed = anticipation_query_embed + self.horizon_query_embed_scale * horizon_bias

        if self.anticipation_temporal_summary:
            temporal_memory = verb_history.permute(1, 0, 2, 3).reshape(self.num_frames, bs * self.num_queries_per_frame, c)
            temporal_query = anticipation_query_embed.permute(1, 0, 2, 3).reshape(n_h, bs * self.num_queries_per_frame, c)
            temporal_summary, _ = self.anticipation_temporal_attn(
                temporal_query,
                temporal_memory,
                temporal_memory,
                need_weights=False,
            )
            anticipation_query_embed = self.anticipation_temporal_norm(temporal_query + temporal_summary)
            anticipation_query_embed = anticipation_query_embed.view(n_h, bs, self.num_queries_per_frame, c)
            anticipation_query_embed = anticipation_query_embed.permute(0, 2, 1, 3)
            anticipation_query_embed = anticipation_query_embed.reshape(n_h * self.num_queries_per_frame, bs, c)
            return self._apply_text_guidance(
                anticipation_query_embed,
                text_guidance_memory=text_guidance_memory,
                text_guidance_mask=text_guidance_mask,
            )

        anticipation_query_embed = anticipation_query_embed.permute(1, 2, 0, 3).reshape(n_h * self.num_queries_per_frame, bs, c)
        return self._apply_text_guidance(
            anticipation_query_embed,
            text_guidance_memory=text_guidance_memory,
            text_guidance_mask=text_guidance_mask,
        )

    def forward(
        self,
        src,
        mask,
        query_embed,
        pos_embed,
        enable_causal_mask=False,
        text_guidance_memory=None,
        text_guidance_mask=None,
    ):
        # flatten NxCxHxW to HWxNxC  
        # Attention!!! This H and W is not the one on the image.(image is w and h)
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)  # [hw, bs, c] 
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
                # print(query_embed.shape)  # shape [100, 256]
        ho_query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
                # print(query_embed.shape)  # shape [100, 2, 256]
        mask = mask.flatten(1)

        # Encoding
        #tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed, num_frames=h)
                # print(memory.shape)


        if enable_causal_mask:
            causal_mask = torch.tril(torch.ones((self.num_frames, self.num_frames), dtype=torch.bool, device=src.device))
            verb_causal_mask = ~causal_mask.repeat_interleave(self.num_queries_per_frame, dim=1).repeat_interleave(self.num_queries_per_frame, dim=0)  # [num_queries, num_queries]
            anticipation_causal_mask = ~causal_mask[:self.active_horizons,:self.active_horizons].repeat_interleave(self.num_queries_per_frame, dim=1).repeat_interleave(self.num_queries_per_frame, dim=0)  # [num_queries, num_queries]
            ho_causal_mask = verb_causal_mask.repeat(2,2)
        else:
            verb_causal_mask = None
            anticipation_causal_mask = None
            ho_causal_mask = None

        # Object decoding
        ho_tgt = torch.zeros_like(ho_query_embed)
        ho_decoder_out = self.ho_decoder(ho_tgt, memory, tgt_mask=ho_causal_mask, memory_key_padding_mask = mask,
                          pos = pos_embed, query_pos = ho_query_embed)
        ho_decoder_out = ho_decoder_out.transpose(1, 2)     # [num_layers, bs, num_queries*2, c]
        ho_pair_num = ho_decoder_out.shape[2]//2  #200/2
        h_decoder_out = ho_decoder_out[:,:,:ho_pair_num]
        obj_decoder_out = ho_decoder_out[:,:,ho_pair_num:]

        # Interaction decoding
        ho_guidance=(h_decoder_out[-1] + obj_decoder_out[-1])
        verb_query_embed = ho_guidance.permute(1, 0, 2)    # [num_queries, bs, c]
        if self.use_task_query_embedding:
            det_task_embed = self.task_embed.weight[0].view(1, 1, -1)
            verb_query_embed = verb_query_embed + det_task_embed
        verb_query_embed_text = self._apply_text_guidance(
            verb_query_embed,
            text_guidance_memory=text_guidance_memory,
            text_guidance_mask=text_guidance_mask,
        )
        if text_guidance_memory is not None:
            assert self.text_guided_decoder != torch.equal(verb_query_embed_text, verb_query_embed), (
                "Text guidance is enabled but the query embedding is not modified by text guidance."
            )
        verb_tgt = torch.zeros_like(verb_query_embed)
        verb_query_embed = verb_query_embed_text
        verb_decoder_out = self.verb_decoder(verb_tgt, memory, tgt_mask=verb_causal_mask, memory_key_padding_mask=mask,
                                  pos = pos_embed, query_pos = verb_query_embed)
        verb_decoder_out = verb_decoder_out.transpose(1, 2)

        # Anticipation decoding
        if self.anticipation and self.active_horizons > 0:
            anticipation_query_embed=self.anticipation_query_embed.weight.unsqueeze(0).repeat(bs, 1, 1).reshape(bs, self.num_horizons, self.num_queries_per_frame, c)
            anticipation_query_embed = anticipation_query_embed[:, :self.active_horizons]
            anticipation_query_embed = self._build_anticipation_query_embed(
                ho_guidance,
                bs,
                c,
                anticipation_query_embed=anticipation_query_embed,
                #num_queries_per_frame,
                text_guidance_memory=text_guidance_memory,
                text_guidance_mask=text_guidance_mask,
            )
            anticipation_tgt = torch.zeros_like(anticipation_query_embed)
            anticipation_decoder_out = self.anticipation_decoder(anticipation_tgt, memory, tgt_mask=anticipation_causal_mask,memory_key_padding_mask=mask,
                                  pos = pos_embed, query_pos = anticipation_query_embed)
            anticipation_decoder_out = anticipation_decoder_out.transpose(1, 2)
        else:
            anticipation_decoder_out = None

        #decoder_out= (h_decoder_out, obj_decoder_out, verb_decoder_out)
        decoder_out= (h_decoder_out, obj_decoder_out, verb_decoder_out, anticipation_decoder_out)
        # # Par HOI detection
        # ho_tgt = torch.zeros_like(ho_query_embed)
        # ho_decoder_out = self.ho_decoder(ho_tgt, memory, memory_key_padding_mask = mask,
        #                   pos = pos_embed, query_pos = ho_query_embed)
        # ho_decoder_out = ho_decoder_out.transpose(1, 2) # shape: [3, bs, 200, 256]

        # ho_pair_num = ho_decoder_out.shape[2]//2
        # h_decoder_out = ho_decoder_out[:,:,:ho_pair_num]
        # obj_decoder_out = ho_decoder_out[:,:,ho_pair_num:]
        # verb_decoder_out = h_decoder_out + obj_decoder_out

        # return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)
        return decoder_out, memory.permute(1, 2, 0).view(bs, c, h, w)



class SepTransformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        # Share decoder layer
        # share_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
        #                                         dropout, activation, normalize_before)
        # decoder_norm = nn.LayerNorm(d_model)
        # self.share_decoder = TransformerDecoder(share_decoder_layer, num_decoder_layers, decoder_norm,
        #                                   return_intermediate=return_intermediate_dec)

        # Human decoder layer
        h_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.h_decoder = TransformerDecoder(h_decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)
        # Object decoder layer
        obj_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        obj_decoder_norm = nn.LayerNorm(d_model)
        self.obj_decoder = TransformerDecoder(obj_decoder_layer, num_decoder_layers, obj_decoder_norm,
                                          return_intermediate=return_intermediate_dec)
        # Interaction decoder layer
        verb_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        verb_decoder_norm = nn.LayerNorm(d_model)
        self.verb_decoder = TransformerDecoder(verb_decoder_layer, num_decoder_layers, verb_decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

        # learned tgt
        # self.tgt_embed = nn.Embedding(num_queries, hidden_dim)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed):
        batch_size, channels, height, width = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        mask = mask.flatten(1)
        human_query, object_query = query_embed.unsqueeze(1).expand(-1, batch_size, -1).chunk(2)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)

        human = self.h_decoder(
            torch.zeros_like(human_query), memory, memory_key_padding_mask=mask,
            pos=pos_embed, query_pos=human_query,
        )
        objects = self.obj_decoder(
            torch.zeros_like(object_query), memory, memory_key_padding_mask=mask,
            pos=pos_embed, query_pos=object_query,
        )
        verb_query = human[-1] + objects[-1]
        verbs = self.verb_decoder(
            torch.zeros_like(verb_query), memory, memory_key_padding_mask=mask,
            pos=pos_embed, query_pos=verb_query,
        )
        return (
            human.transpose(1, 2), objects.transpose(1, 2), verbs.transpose(1, 2),
            memory.permute(1, 2, 0).view(batch_size, channels, height, width),
        )


class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

        # learned tgt
        # self.tgt_embed = nn.Embedding(num_queries, hidden_dim)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed):
        # flatten NxCxHxW to HWxNxC  
        # Attention!!! This H and W is not the one on the image.(image is w and h)

        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)  # [hw, bs, c] 
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
                # print(query_embed.shape)  # shape [100, 256]
        mask = mask.flatten(1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1) 
                # print(query_embed.shape)  # shape [100, 2, 256]

        # tgt = self.tgt_embed.weight.unsqueeze(1).repeat(1, bs, 1) 
        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed, num_frames=h)
                # print(memory.shape)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                          pos=pos_embed, query_pos=query_embed)
                # print(hs.shape)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)




class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None, divided_st=False):
        super().__init__()
        self.num_layers = num_layers
        self.divided_st = divided_st
        if self.divided_st: 
            self.num_layers_s=3
            self.num_layers=num_layers - self.num_layers_s
            self.layers_s = _get_clones(encoder_layer, self.num_layers_s)
            print(f'Factorized encoder with spatial: {self.num_layers_s}')
        self.layers = _get_clones(encoder_layer, self.num_layers)
        self.norm = norm

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None, num_frames=None):  
        if self.divided_st:
            n, b, c = src.shape
            src = src.reshape(num_frames, -1, b, c).permute(1,2,0,3).flatten(1,2)  # [hw, bs*t, c] 
            pos = pos.reshape(num_frames, -1, b, c).permute(1,2,0,3).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, num_frames, -1).flatten(0, 1)   # [b*t, hw]
            
            for layer in self.layers_s:
                src = layer(src, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos, num_frames=num_frames)

            src=src.reshape(-1, b, num_frames, c).transpose(0,2).flatten(1,2)   # [t, bs*hw, c]
            pos = pos.reshape(-1, b, num_frames, c).transpose(0,2).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, num_frames, -1).transpose(1,2).flatten(0, 1)   # [b*hw, t]

        output = src
        for layer in self.layers:
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos, num_frames=num_frames)

        if self.norm is not None:
            output = self.norm(output)

        if self.divided_st:
            output=output.reshape(num_frames, b, -1, c).transpose(1, 2).flatten(0, 1)  # [t*hw, bs, c]
            
        return output


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            # layer = self.layers[0]
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False, divided_st=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self.divided_st = divided_st
        
        if divided_st:
            print('Factorized attention')
            self.temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
            self.norm3 = nn.LayerNorm(d_model)
            self.dropout3 = nn.Dropout(dropout)
            self.temporal_fc = nn.Linear(d_model, d_model)
        print('Use pre_norm' if self.normalize_before else 'Use post_norm')
    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None, num_frames=None):
         
        if self.divided_st:
            n, b, c = src.shape
            src = src.reshape(num_frames, -1, b, c).transpose(1,2).flatten(1,2)  # [t, bs*hw, c] 
            pos = pos.reshape(num_frames, -1, b, c).transpose(1,2).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, num_frames, -1).transpose(1,2).flatten(0, 1)
            all_pad = src_key_padding_mask.all(dim=-1)
            if all_pad.any():
                src_key_padding_mask1 = src_key_padding_mask.clone()
                src_key_padding_mask[all_pad, 0] = False
            
            q = k = self.with_pos_embed(src, pos)
            src2 = self.temporal_attn(q, k, value=src, attn_mask=src_mask,
                                  key_padding_mask=src_key_padding_mask,
                                  need_weights=False)[0]
            src2 = self.temporal_fc(src2)
            if all_pad.any():
                src2[:, all_pad, :] = 0.0
                src_key_padding_mask=src_key_padding_mask1
            src = self.norm3(src + self.dropout3(src2))

            src=src.reshape(num_frames, b, -1, c).transpose(0,2).flatten(1,2)   # [hw, bs*t, c]
            pos = pos.reshape(num_frames, b, -1, c).transpose(0,2).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, -1, num_frames).transpose(1,2).flatten(0, 1)
        
        all_pad = src_key_padding_mask.all(dim=-1)
        if all_pad.any():
            src_key_padding_mask1 = src_key_padding_mask.clone()
            src_key_padding_mask[all_pad, 0] = False

        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask,
                              need_weights=False)[0]     #spatial
        if all_pad.any():
            src2[:, all_pad, :] = 0.0
            src_key_padding_mask=src_key_padding_mask1
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        if self.divided_st:
            src=src.reshape(-1, b, num_frames, c).permute(2,0,1,3).flatten(0,1)
        
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None, num_frames=None):
        if self.divided_st:
            print('PreNorm')
            n, b, c = src.shape
            src = src.reshape(num_frames, -1, b, c).transpose(1,2).flatten(1,2)  # [t, bs*hw, c] 
            pos = pos.reshape(num_frames, -1, b, c).transpose(1,2).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, num_frames, -1).transpose(1,2).flatten(0, 1)
            all_pad = src_key_padding_mask.all(dim=-1)
            if all_pad.any():
                src_key_padding_mask1 = src_key_padding_mask.clone()
                src_key_padding_mask[all_pad, 0] = False
                
            src = self.norm3(src)
            q = k = self.with_pos_embed(src, pos)
            src2 = self.temporal_attn(q, k, value=src, attn_mask=src_mask,
                                  key_padding_mask=src_key_padding_mask,
                                  need_weights=False)[0]
            src2 = self.temporal_fc(src2)
            if all_pad.any():
                valid=(~all_pad).to(dtype=src2.dtype, device=src2.device)
                src2=src2*valid[None,:,None]
                src_key_padding_mask=src_key_padding_mask1
            src = src + self.dropout3(src2)

            src=src.reshape(num_frames, b, -1, c).transpose(0,2).flatten(1,2)   # [hw, bs*t, c]
            pos = pos.reshape(num_frames, b, -1, c).transpose(0,2).flatten(1,2)
            src_key_padding_mask = src_key_padding_mask.reshape(b, -1, num_frames).transpose(1,2).flatten(0, 1)
        
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask,
                              need_weights=False)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)

        if self.divided_st:
            src=src.reshape(-1, b, num_frames, c).permute(2,0,1,3).flatten(0,1)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None, num_frames=None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos, num_frames=num_frames)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos, num_frames=num_frames)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask,
                              need_weights=False)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask,
                                   need_weights=False)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask,
                              need_weights=False)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask,
                                   need_weights=False)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    if args.model_file in ('RLIP_ParSeDA', 'RLIP_ParSeDA_LSTM'):
        standalone_rlip = args.model_file == 'RLIP_ParSeDA'
        print('RLIP_ParSeDABDeformableTransformer_v2...')
        return RLIP_ParSeDABDeformableTransformer_v2(
            d_model=args.hidden_dim,
            nhead=args.nheads,
            num_encoder_layers=args.enc_layers,
            num_decoder_layers=args.dec_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            activation="relu",
            return_intermediate_dec=True,
            num_feature_levels=args.num_feature_levels,
            dec_n_points=args.dec_n_points,
            enc_n_points=args.enc_n_points,
            two_stage=False,
            two_stage_num_proposals=args.num_queries,
            use_dab=True,
            text_encoder_type=args.text_encoder_type if standalone_rlip else "roberta-base",
            freeze_text_encoder=standalone_rlip and args.freeze_text_encoder,
            args=args,
        )
    if args.model_file in ('QPIC', 'QPIC_LSTM'):
        return Transformer(
            d_model=args.hidden_dim,
            dropout=args.dropout,
            nhead=args.nheads,
            dim_feedforward=args.dim_feedforward,
            num_encoder_layers=args.enc_layers,
            num_decoder_layers=args.dec_layers,
            normalize_before=args.pre_norm,
            return_intermediate_dec=True,
        )
    if args.model_file == 'HOIDA':
        print('Building Fully Disentangled transformer version2...')
        return SepTransformerv2(
            d_model=args.hidden_dim,
            dropout=args.dropout,
            nhead=args.nheads,
            dim_feedforward=args.dim_feedforward,
            num_encoder_layers=args.enc_layers,
            num_decoder_layers=args.dec_layers,
            normalize_before=args.pre_norm,
            return_intermediate_dec=True,
            num_frames=1 if args.sample_mode == 'frame' else args.max_length,
            num_queries=args.num_queries,
            anticipation=args.anticipation and args.sample_mode != 'frame',
            use_task_query_embedding=args.use_task_query_embedding,
            use_horizon_query_embedding=args.use_horizon_query_embedding,
            horizon_query_embed_scale=args.horizon_query_embed_scale,
            anticipation_temporal_summary=args.anticipation_temporal_summary,
            text_guided_decoder=args.text_guided_decoder,
            text_guided_decoder_scale=args.text_guided_decoder_scale,
        )
    raise ValueError(f"Unknown model name {args.model_file!r}.")


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
