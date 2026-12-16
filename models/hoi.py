import copy
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from transformers import RobertaModel, RobertaTokenizerFast, BertTokenizerFast, BertModel

from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size,
                       is_dist_avail_and_initialized, inverse_sigmoid)
import math
from torch.nn.utils.rnn import pad_sequence
from .ParSetransformer import FeatureResizer
from .backbone import build_backbone
from .DDETR_backbone import build_backbone as build_deformable_backbone
from .matcher import build_matcher, build_temporal_frame_weights
from .position_encoding import PositionEmbeddingSine
from .swin.backbone import build_backbone as build_swin_backbone
from .transformer import build_transformer
from datasets.priors.text_prompts import normalize_text_label, render_verb_prompts


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def norm_tensor(tensor):
    norm = torch.norm(tensor, p = 'fro', dim = -1).unsqueeze(dim = -1).expand_as(tensor)
    return tensor/norm


class HOIDA(nn.Module):
    def __init__(self, backbone, transformer, num_frames, num_obj_classes, num_verb_classes, num_queries,
                 aux_loss=False, subject_class=False, anticipation=False, args=None):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        # NOTE add in clip model
        self.num_frames = num_frames
        self.num_verb_classes = num_verb_classes
        self.use_text_verb_prior = bool(args is not None and getattr(args, "use_text_verb_prior", False))
        self.text_verb_prompt_style = getattr(args, "text_verb_prompt_style", "label")
        self.use_no_obj_token = getattr(args, "use_no_obj_token", True)
        self.query_embed = nn.Embedding(num_queries*2, hidden_dim)
        if self.use_text_verb_prior:
            text_encoder_type = getattr(args, "text_encoder_type", "roberta-base")
            local_files_only = bool(getattr(args, "local_files_only_text_encoder", True))
            if "roberta" in text_encoder_type:
                try:
                    self.tokenizer = RobertaTokenizerFast.from_pretrained(
                        text_encoder_type,
                        local_files_only=local_files_only,
                    )
                    self.text_encoder = RobertaModel.from_pretrained(
                        text_encoder_type,
                        local_files_only=local_files_only,
                    )
                except OSError as exc:
                    if local_files_only:
                        raise OSError(
                            f"Failed to load local HuggingFace assets for '{text_encoder_type}'. "
                            "Either pre-download the tokenizer/model weights into the local cache "
                            "or rerun with --no-local_files_only_text_encoder."
                        ) from exc
                    raise
            elif "bert" in text_encoder_type:
                try:
                    self.tokenizer = BertTokenizerFast.from_pretrained(
                        text_encoder_type,
                        local_files_only=local_files_only,
                    )
                    self.text_encoder = BertModel.from_pretrained(
                        text_encoder_type,
                        local_files_only=local_files_only,
                    )
                except OSError as exc:
                    if local_files_only:
                        raise OSError(
                            f"Failed to load local HuggingFace assets for '{text_encoder_type}'. "
                            "Either pre-download the tokenizer/model weights into the local cache "
                            "or rerun with --no-local_files_only_text_encoder."
                        ) from exc
                    raise
            else:
                raise ValueError(f"Unsupported text encoder type for HOIDA: {text_encoder_type}")

            if getattr(args, "freeze_text_encoder", False):
                for p in self.text_encoder.parameters():
                    p.requires_grad_(False)

            config = self.text_encoder.config
            self.resizer = FeatureResizer(
                input_feat_size=config.hidden_size,
                output_feat_size=hidden_dim,
                dropout=0.1,
            )
            self.projection_text = nn.Linear(hidden_dim, hidden_dim)
            prior_prob = 0.01
            self.bias_c = -math.log((1 - prior_prob) / prior_prob)
            self.bias_pred_a = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32), requires_grad=True)
            self.bias_obj_a = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32), requires_grad=True)
            self.verb_class_embed = None
            self.obj_class_embed = None
        else:
            self.verb_class_embed = nn.Linear(hidden_dim, num_verb_classes)
            self.obj_class_embed = nn.Linear(hidden_dim, num_obj_classes + 1)
        # self.obj_class_embed = MLP(hidden_dim, hidden_dim, num_obj_classes + 1, 3)
        # self.verb_class_embed = MLP(hidden_dim, hidden_dim, num_verb_classes, 3)
        self.sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        if anticipation:
            if self.use_text_verb_prior:
                self.anticipation_verb_class_embed = None
            else:
                self.anticipation_verb_class_embed = nn.Linear(hidden_dim, num_verb_classes)
        backbone_num_channels = backbone.num_channels[-1] if isinstance(backbone.num_channels, (list, tuple)) else backbone.num_channels
        self.input_proj = nn.Conv2d(backbone_num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.subject_class = subject_class
        self.anticipation=anticipation
        self.num_future_horizons = 4
        self.enable_task_orth_loss = bool(args is not None and getattr(args, "task_orth_coef", 0.0) > 0)
        self.enable_horizon_orth_loss = bool(args is not None and getattr(args, "horizon_orth_coef", 0.0) > 0)
        self._cached_text_key = None
        self._cached_text_guidance_memory = None
        self._cached_text_prototypes = None

    def _clear_text_cache(self):
        self._cached_text_key = None
        self._cached_text_guidance_memory = None
        self._cached_text_prototypes = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._clear_text_cache()
        return self

    def _get_batch_text_labels(self, text, prompt, use_no_obj_token):
        if text is None:
            raise ValueError("HOIDA with --use_text_verb_prior expects raw text inputs.")
        if isinstance(text, tuple):
            raise ValueError("HOIDA text prior expects raw (obj_classes, verb_classes) pairs, not RLIP memory-cache text.")

        batch_obj_text = None
        batch_verb_text = None
        for sample_text in text:
            if len(sample_text) != 2:
                raise ValueError("Each text sample must provide (obj_classes, verb_classes).")
            sample_obj_text = list(sample_text[0])
            sample_verb_text = list(sample_text[1])
            if batch_obj_text is None:
                batch_obj_text = sample_obj_text
            elif batch_obj_text != sample_obj_text:
                raise ValueError("HOIDA text guidance expects a shared object vocabulary across the batch.")
            if batch_verb_text is None:
                batch_verb_text = sample_verb_text
            elif batch_verb_text != sample_verb_text:
                raise ValueError("HOIDA text prior expects a shared verb vocabulary across the batch.")

        if batch_obj_text is None or batch_verb_text is None:
            raise ValueError("HOIDA text prior received an empty text batch.")
        if len(batch_verb_text) != self.num_verb_classes:
            raise ValueError(
                f"Expected {self.num_verb_classes} verb prototypes, got {len(batch_verb_text)}."
            )
        if use_no_obj_token:
            batch_obj_text.append("no object")
        batch_obj_text = [normalize_text_label(label) for label in batch_obj_text]
        batch_verb_text = render_verb_prompts(
            batch_verb_text, style=self.text_verb_prompt_style, natural_prompts=prompt
        )
        return batch_obj_text, batch_verb_text

    def _build_text_cache_key(self, batch_obj_text, batch_verb_text, device):
        return (
            tuple(batch_obj_text),
            tuple(batch_verb_text),
            str(device),
        )

    def _encode_text_guidance_and_verb_prototypes(self, text, prompt, device, use_no_obj_token):
        batch_obj_text, batch_verb_text = self._get_batch_text_labels(text, prompt, use_no_obj_token=use_no_obj_token)
        cache_key = self._build_text_cache_key(batch_obj_text, batch_verb_text, device)
        if (not self.training) and self._cached_text_key == cache_key:
            _obj_prototypes = self._cached_text_prototypes[:len(batch_obj_text)]
            _verb_prototypes = self._cached_text_prototypes[len(batch_obj_text):]
            return self._cached_text_guidance_memory, (_obj_prototypes, _verb_prototypes)

        flat_text = batch_obj_text + batch_verb_text  #list[78+50]
        tokenized_text = self.tokenizer.batch_encode_plus(
            flat_text,
            padding="longest",
            return_tensors="pt",
        ).to(device)                 #tokenized_text:{'input_ids':[Nobj+Npred, L=11], 'attention_mask': [Nobj+Npred, L=11]}  L:dmodel
        encoded_text = self.text_encoder(**tokenized_text)
        pooled_text = encoded_text.pooler_output   #[N,D=768]
        if pooled_text is None:
            pooled_text = encoded_text.last_hidden_state[:, 0]
        text_memory = self.resizer(pooled_text)
        text_guidance_memory = text_memory
        text_prototypes = self.projection_text(F.normalize(text_memory, p=2, dim=-1) / 2.0)
        obj_prototypes = text_prototypes[:len(batch_obj_text)]
        verb_prototypes = text_prototypes[len(batch_obj_text):]
        if not self.training:
            self._cached_text_key = cache_key
            self._cached_text_guidance_memory = text_guidance_memory.detach()
            self._cached_text_prototypes = text_prototypes.detach()
        return text_guidance_memory, (obj_prototypes, verb_prototypes)

    def _compute_text_prior_logits(self, decoder_out, text_prototypes, bias_a, bias_c=None):
        batch_text_prototypes = text_prototypes.unsqueeze(0).expand(decoder_out.shape[1], -1, -1)
        logits = []
        for layer_out in decoder_out:
            if bias_c:
                logits.append(
                    torch.einsum('bqd,bvd->bqv', layer_out + bias_a, batch_text_prototypes) + bias_c
                )
            else:
                logits.append(
                    torch.einsum('bqd,bvd->bqv', layer_out + bias_a, batch_text_prototypes)
                )
        return torch.stack(logits, dim=0)

    def _build_future_valid_mask(self, targets, batch_size, device, dtype):
        if targets is None or len(targets) != batch_size:
            return None

        future_horizons = [1, 3, 5, 7]
        valid_mask = torch.zeros((batch_size, self.num_future_horizons), device=device, dtype=dtype)
        for batch_idx, target in enumerate(targets):
            future_values = target.get("future", [])
            if torch.is_tensor(future_values):
                future_values = future_values.tolist()
            future_set = {int(future) for future in future_values}
            for horizon_idx, horizon in enumerate(future_horizons):
                if horizon in future_set:
                    valid_mask[batch_idx, horizon_idx] = 1.0
        return valid_mask

    def _compute_orth_regularizers(self, verb_decoder_out, anticipation_decoder_out, targets=None):
        """Compute orthogonality using the normalized detection and anticipation outputs."""
        ref = verb_decoder_out[-1]
        zero = 0.0 * ref.sum()
        if anticipation_decoder_out is None:
            return zero, zero

        bs, total_queries, hidden_dim = ref.shape
        if self.num_frames <= 0 or total_queries % self.num_frames != 0:
            return zero, zero

        queries_per_frame = total_queries // self.num_frames
        if queries_per_frame == 0:
            return zero, zero

        det_last = ref.view(bs, self.num_frames, queries_per_frame, hidden_dim)[:, -1]
        ant_last = anticipation_decoder_out[-1]
        expected_ant = self.num_future_horizons * queries_per_frame
        if ant_last.shape[1] != expected_ant:
            return zero, zero

        valid_future_mask = self._build_future_valid_mask(targets, bs, ref.device, ref.dtype)
        if valid_future_mask is None or valid_future_mask.sum().item() == 0:
            return zero, zero

        ant = ant_last.view(bs, self.num_future_horizons, queries_per_frame, hidden_dim)
        residuals = ant - det_last[:, None]
        
        # normalize det and ant directly, no residual
        det_norm = F.normalize(det_last, p=2, dim=-1, eps=1e-12)
        res_norm = F.normalize(residuals, p=2, dim=-1, eps=1e-12)

        # detection vs anticipation residual orthogonality
        task_scores = (det_norm[:, None] * res_norm).sum(dim=-1).pow(2)
        task_mask = valid_future_mask.unsqueeze(-1).expand_as(task_scores)
        task_orth = (task_scores * task_mask).sum() / task_mask.sum().clamp_min(1.0)

        # pairwise orthogonality among residuals of future horizons [1, 3, 5, 7]
        pair_losses = []
        for i in range(self.num_future_horizons - 1):
            for j in range(i + 1, self.num_future_horizons):
                pair_scores = (res_norm[:, i] * res_norm[:, j]).sum(dim=-1).pow(2)
                pair_mask = (valid_future_mask[:, i] * valid_future_mask[:, j]).unsqueeze(-1).expand_as(pair_scores)
                if pair_mask.sum().item() > 0:
                    pair_losses.append((pair_scores * pair_mask).sum() / pair_mask.sum().clamp_min(1.0))
        horizon_orth = torch.stack(pair_losses).mean() if pair_losses else zero
        return task_orth, horizon_orth

    def forward(self, samples: NestedTensor, **kwargs):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)
        # print(len(pos))
        # print(pos[-1].shape)
        # features: [features_tensor from layer4,]
        # pos: [pos embedding for features from layer4, ]
        #      layer4 pos embedding shape like: [2, 256, 18, 25]

        src, mask = features[-1].decompose()
        # NOTE add in clip model
        src_proj = self.input_proj(src)
        n,c,h,w = src_proj.shape
        assert mask is not None
        # NOTE add in clip model
        src_proj = src_proj.reshape(n//self.num_frames, self.num_frames, c, h, w).permute(0,2,1,3,4).flatten(-2)  # [Bs, C, T, H*W]
        mask = mask.reshape(n//self.num_frames, self.num_frames, h*w)    # [Bs, T, H*W]
        pos_last = pos[-1]
        if pos_last.dim() == 4:
            pos = pos_last.reshape(n // self.num_frames, self.num_frames, c, h, w).permute(0, 2, 1, 3, 4).flatten(-2)
        else:
            pos = pos_last.permute(0, 2, 1, 3, 4).flatten(-2)   # [Bs, C, T, H*W]

        text_prototypes = None
        text_guidance_memory = None
        text_guidance_mask = None
        if self.use_text_verb_prior:
            text_guidance_memory, text_prototypes = self._encode_text_guidance_and_verb_prototypes(
                kwargs.get("text"),
                kwargs.get("prompt"),
                src_proj.device,
                use_no_obj_token=self.use_no_obj_token,
            )
            batch_size = src_proj.shape[0]
            text_guidance_memory = text_guidance_memory.unsqueeze(1).expand(-1, batch_size, -1)
            text_guidance_mask = torch.zeros(
                (batch_size, text_guidance_memory.shape[0]),
                dtype=torch.bool,
                device=src_proj.device,
            )

        decoder_out, hs = self.transformer(
            src_proj,
            mask,
            self.query_embed.weight,
            pos,
            text_guidance_memory=text_guidance_memory,
            text_guidance_mask=text_guidance_mask,
        )
        #h_decoder_out, obj_decoder_out, verb_decoder_out = decoder_out
        h_decoder_out, obj_decoder_out, verb_decoder_out, anticipation_decoder_out = decoder_out

        outputs_sub_coord = self.sub_bbox_embed(h_decoder_out).sigmoid()
        outputs_obj_coord = self.obj_bbox_embed(obj_decoder_out).sigmoid()

        outputs_verb_class_future = [None] * (verb_decoder_out.shape[0])   # num_layers
        if self.use_text_verb_prior:
            obj_prototypes, verb_prototypes = text_prototypes
            outputs_verb_class = self._compute_text_prior_logits(verb_decoder_out, verb_prototypes, bias_a=self.bias_pred_a, bias_c=self.bias_c)
            outputs_obj_class = self._compute_text_prior_logits(obj_decoder_out, obj_prototypes, bias_a=self.bias_obj_a)
            if anticipation_decoder_out is not None:
                outputs_verb_class_future = self._compute_text_prior_logits(anticipation_decoder_out, verb_prototypes, bias_a=self.bias_pred_a, bias_c=self.bias_c)
        else:
            outputs_verb_class = self.verb_class_embed(verb_decoder_out)
            outputs_obj_class = self.obj_class_embed(obj_decoder_out)
            if anticipation_decoder_out is not None:
                outputs_verb_class_future = self.anticipation_verb_class_embed(anticipation_decoder_out)

        '''
        if self.anticipation:
            split_size= [x * outputs_verb_class.shape[2] // (self.num_frames+4) for x in [self.num_frames, 4]]
            outputs_verb_class, outputs_verb_class_future = torch.split(outputs_verb_class, split_size, dim=2)
        else:
            outputs_verb_class_future = [None] * (verb_decoder_out.shape[0])   # num_layers
        '''
        out = {'pred_obj_logits': outputs_obj_class[-1], 'pred_verb_logits': outputs_verb_class[-1],
               'pred_sub_boxes': outputs_sub_coord[-1], 'pred_obj_boxes': outputs_obj_coord[-1]}
        if self.enable_task_orth_loss or self.enable_horizon_orth_loss:
            task_orth_loss, horizon_orth_loss = self._compute_orth_regularizers(
                verb_decoder_out,
                anticipation_decoder_out,
                targets=kwargs.get("targets"),
            )
            if self.enable_task_orth_loss:
                out['task_orth_loss'] = task_orth_loss
            if self.enable_horizon_orth_loss:
                out['horizon_orth_loss'] = horizon_orth_loss
        if anticipation_decoder_out is not None:
            out['anticipation_verb_logits'] = outputs_verb_class_future[-1]
            '''if self.subject_class:
            outputs_sub_class = self.obj_class_embed(h_decoder_out)
            out.update({'pred_sub_logits': outputs_sub_class[-1]})'''
            if self.aux_loss:
            # Using aux loss means that you will add loss to every intermidiate layer.
                out['aux_outputs'] = self._set_aux_loss(outputs_obj_class, outputs_verb_class,
                                                        outputs_sub_coord, outputs_obj_coord, outputs_verb_class_future)
        else:
            if self.aux_loss:
                # Using aux loss means that you will add loss to every intermidiate layer.
                out['aux_outputs'] = self._set_aux_loss( outputs_obj_class, outputs_verb_class,
                                                        outputs_sub_coord, outputs_obj_coord)
        return out


    @torch.jit.unused
    def _set_aux_loss(self, outputs_obj_class, outputs_verb_class, outputs_sub_coord, outputs_obj_coord, outputs_verb_class_future=None, outputs_sub_class = None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if outputs_verb_class_future is None:
            return [{'pred_obj_logits': a, 'pred_verb_logits': b, 'pred_sub_boxes': c, 'pred_obj_boxes': d}
                    for a, b, c, d in zip(outputs_obj_class[:-1], outputs_verb_class[:-1],
                                        outputs_sub_coord[:-1], outputs_obj_coord[:-1])]
        else:
            return [{'pred_obj_logits': a, 'pred_verb_logits': b, 'pred_sub_boxes': c, 'pred_obj_boxes': d, 'anticipation_verb_logits': e}
                for a, b, c, d, e in zip(outputs_obj_class[:-1], outputs_verb_class[:-1],
                                      outputs_sub_coord[:-1], outputs_obj_coord[:-1], outputs_verb_class_future[:-1])]


# Baseline
class RLIP_ParSeDA(nn.Module):
    """ This is the DAB-Deformable-DETR for object detection """
    def __init__(self, backbone, transformer, num_queries, num_feature_levels,
                 aux_loss=True, with_box_refine=True, two_stage=False,
                 use_dab=True,
                 num_patterns=0,
                 random_refpoints_xy=False,
                 subject_class = False,
                 pseudo_verb=False,
                 args=None):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            with_box_refine: iterative bounding box refinement
            two_stage: two-stage Deformable DETR
            use_dab: using dynamic anchor boxes formulation
            num_patterns: number of pattern embeddings
            random_refpoints_xy: random init the x,y of anchor boxes and freeze them. (It sometimes helps to improve the performance)
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        # self.class_embed = nn.Linear(hidden_dim, num_classes)
        # self.obj_class_embed = nn.Linear(hidden_dim, num_obj_classes + 1)
        # self.verb_class_embed = nn.Linear(hidden_dim, num_verb_classes)
        # self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.num_feature_levels = num_feature_levels
        self.use_dab = use_dab
        self.num_patterns = num_patterns
        self.random_refpoints_xy = random_refpoints_xy

        ### version 5 for classification
        self.projection_text = nn.Linear(hidden_dim, hidden_dim)
        prior_prob = 0.01
        self.bias_c = -math.log((1 - prior_prob) / prior_prob)
        self.bias_obj_a = nn.Parameter(torch.zeros((256,), dtype = torch.float32), requires_grad = True)
        self.bias_pred_a = nn.Parameter(torch.zeros((256,), dtype = torch.float32), requires_grad = True)

        if not two_stage:
            if not use_dab:
                self.query_embed = nn.Embedding(num_queries, hidden_dim*2)
            else:
                self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
                self.verb_tgt_embed = nn.Embedding(num_queries, hidden_dim)
                self.refpoint_embed = nn.Embedding(num_queries, 4)
                if random_refpoints_xy:
                    # import ipdb; ipdb.set_trace()
                    self.refpoint_embed.weight.data[:, :2].uniform_(0,1)
                    self.refpoint_embed.weight.data[:, :2] = inverse_sigmoid(self.refpoint_embed.weight.data[:, :2])
                    self.refpoint_embed.weight.data[:, :2].requires_grad = False

        assert self.num_patterns == 0
        if self.num_patterns > 0:
            self.patterns_embed = nn.Embedding(self.num_patterns, hidden_dim)

        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.two_stage = two_stage

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        # self.verb_class_embed.bias.data = torch.ones(num_verb_classes) * bias_value
        # self.obj_class_embed.bias.data = torch.ones(num_obj_classes + 1) * bias_value
        nn.init.constant_(self.sub_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.sub_bbox_embed.layers[-1].bias.data, 0)
        nn.init.constant_(self.obj_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.obj_bbox_embed.layers[-1].bias.data, 0)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = (transformer.decoder.num_layers + 1) if two_stage else transformer.ho_decoder.num_layers
        if with_box_refine:
            # self.verb_class_embed = _get_clones(self.verb_class_embed, num_pred)
            # self.obj_class_embed = _get_clones(self.obj_class_embed, num_pred)

            self.sub_bbox_embed = _get_clones(self.sub_bbox_embed, num_pred * 2)
            nn.init.constant_(self.sub_bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.transformer.ho_decoder.sub_bbox_embed = self.sub_bbox_embed[:num_pred]
            self.transformer.verb_decoder.sub_bbox_embed = self.sub_bbox_embed[num_pred:]

            self.obj_bbox_embed = _get_clones(self.obj_bbox_embed, num_pred * 2)
            nn.init.constant_(self.obj_bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.transformer.ho_decoder.obj_bbox_embed = self.obj_bbox_embed[:num_pred]
            self.transformer.verb_decoder.obj_bbox_embed = self.obj_bbox_embed[num_pred:]
        else:
            nn.init.constant_(self.sub_bbox_embed.layers[-1].bias.data[2:], -2.0)
            nn.init.constant_(self.obj_bbox_embed.layers[-1].bias.data[2:], -2.0)
            # self.verb_class_embed = nn.ModuleList([self.verb_class_embed for _ in range(num_pred)])
            # self.obj_class_embed = nn.ModuleList([self.obj_class_embed for _ in range(num_pred)])
            self.sub_bbox_embed = nn.ModuleList([self.sub_bbox_embed for _ in range(num_pred)])
            self.obj_bbox_embed = nn.ModuleList([self.obj_bbox_embed for _ in range(num_pred)])
            self.transformer.ho_decoder.sub_bbox_embed = None
            self.transformer.ho_decoder.obj_bbox_embed = None
            self.transformer.verb_decoder.sub_bbox_embed = None
            self.transformer.verb_decoder.obj_bbox_embed = None

        if with_box_refine:
            # Freeze only verb-decoder bbox heads (second half clones).
            for bbox_head in self.transformer.verb_decoder.sub_bbox_embed:
                for p in bbox_head.parameters():
                    p.requires_grad_(False)
            for bbox_head in self.transformer.verb_decoder.obj_bbox_embed:
                for p in bbox_head.parameters():
                    p.requires_grad_(False)

        if two_stage:
            # hack implementation for two-stage
            self.transformer.decoder.class_embed = self.class_embed
            for box_embed in self.bbox_embed:
                nn.init.constant_(box_embed.layers[-1].bias.data[2:], 0.0)

        self.subject_class = subject_class
        self.pseudo_verb = pseudo_verb
        self.pseudo_verb_mode = "online"    # "offline"



    def forward(self, samples: NestedTensor,
                      encode_and_save=True,
                      memory_cache=None,
                      **kwargs):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x (num_classes + 1)]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, height, width). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)

        if encode_and_save:
            features, pos = self.backbone(samples)

            srcs = []
            masks = []
            for l, feat in enumerate(features):
                src, mask = feat.decompose()
                srcs.append(self.input_proj[l](src))
                masks.append(mask)
                assert mask is not None
            # import ipdb; ipdb.set_trace()

            if self.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.num_feature_levels):
                    if l == _len_srcs:
                        src = self.input_proj[l](features[-1].tensors)
                    else:
                        src = self.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    pos.append(pos_l)

            if self.two_stage:
                query_embeds = None
            elif self.use_dab:
                if self.num_patterns == 0:
                    # Currently, we only support cases when self.num_patterns == 0.
                    tgt_embed = self.tgt_embed.weight           # nq, 256
                    verb_tgt_embed = self.verb_tgt_embed.weight # nq, 256
                    refanchor = self.refpoint_embed.weight      # nq, 4
                    query_embeds = torch.cat((tgt_embed, verb_tgt_embed, refanchor), dim=1)
                else:
                    # TODO
                    # multi patterns
                    tgt_embed = self.tgt_embed.weight           # nq, 256
                    pat_embed = self.patterns_embed.weight      # num_pat, 256
                    tgt_embed = tgt_embed.repeat(self.num_patterns, 1) # nq*num_pat, 256
                    pat_embed = pat_embed[:, None, :].repeat(1, self.num_queries, 1).flatten(0, 1) # nq*num_pat, 256
                    tgt_all_embed = tgt_embed + pat_embed
                    refanchor = self.refpoint_embed.weight.repeat(self.num_patterns, 1)      # nq*num_pat, 4
                    query_embeds = torch.cat((tgt_all_embed, refanchor), dim=1)
            else:
                query_embeds = self.query_embed.weight

            # targets = None # kwargs['targets'] if self.verb_tagger else None

            memory_cache = self.transformer(srcs = srcs,
                                            masks = masks,
                                            pos_embeds = pos,
                                            query_embed = query_embeds,
                                            text = kwargs['text'],
                                            encode_and_save = True,)
                                            # targets = targets)
            return memory_cache
        else:
            hs_ho_dec, hs_verb_dec, text_dec, init_reference, inter_references, hs_ho_bf_fusion, hs_verb_bf_fusion, enc_outputs_class, enc_outputs_coord_unact = \
                        self.transformer(masks = memory_cache["masks"],
                                         query_embed = memory_cache["ho_query_embed"],
                                         encode_and_save = False,
                                         text_memory=memory_cache["text_memory_resized"],
                                         img_memory=memory_cache["img_memory"],
                                         text_attention_mask=memory_cache["text_attention_mask"],
                                         obj_pred_names_sums=memory_cache["obj_pred_names_sums"],
                                         spatial_shapes=memory_cache["spatial_shapes"],
                                         level_start_index=memory_cache["level_start_index"],
                                         valid_ratios=memory_cache["valid_ratios"])

            hs_h, hs_o = hs_ho_dec[:,:,:self.num_queries//2], hs_ho_dec[:,:,self.num_queries//2:]
            obj_pred_names_sums = memory_cache["obj_pred_names_sums"]
            max_obj_text_len = torch.max(obj_pred_names_sums[:,0])
            max_pred_text_len = torch.max(obj_pred_names_sums[:,1])
            text_len = max_obj_text_len + max_pred_text_len

            outputs_verb_classes = []
            outputs_obj_classes = []
            outputs_sub_classes = []
            outputs_sub_coords = []
            outputs_obj_coords = []
            for lvl in range(hs_h.shape[0]):
                # Only the last decoder level is returned when there is no aux loss, so skip the others
                # at inference to avoid computing/stacking unused logits and boxes.
                if not self.aux_loss and not self.training and lvl != hs_h.shape[0] - 1:
                    continue
                if lvl == 0:
                    sub_reference, obj_reference = init_reference  # ref_points = 4
                    # sub_reference = obj_reference = init_reference # ref_points = 2
                else:
                    sub_reference, obj_reference = inter_references[lvl - 1]
                sub_reference = inverse_sigmoid(sub_reference)
                obj_reference = inverse_sigmoid(obj_reference)

                sub_tmp = self.sub_bbox_embed[lvl](hs_h[lvl])
                if sub_reference.shape[-1] == 4:
                    sub_tmp += sub_reference
                else:
                    assert sub_reference.shape[-1] == 2
                    sub_tmp[..., :2] += sub_reference
                outputs_sub_coord = sub_tmp.sigmoid()
                outputs_sub_coords.append(outputs_sub_coord)

                obj_tmp = self.obj_bbox_embed[lvl](hs_o[lvl])
                if obj_reference.shape[-1] == 4:
                    obj_tmp += obj_reference
                else:
                    assert obj_reference.shape[-1] == 2
                    obj_tmp[..., :2] += obj_reference
                outputs_obj_coord = obj_tmp.sigmoid()
                outputs_obj_coords.append(outputs_obj_coord)

                ### Version 5 for cross-entropy and focal BCE with the bias trick
                text_memory = F.normalize(text_dec[lvl].transpose(0, 1), p=2, dim=-1)
                proj_text_memory = self.projection_text(text_memory / 2.0)
                # print(proj_text_memory.shape)
                obj_text = proj_text_memory[:,:max_obj_text_len]
                pred_text = proj_text_memory[:,max_obj_text_len:(max_obj_text_len + max_pred_text_len)]
                assert (max_obj_text_len + max_pred_text_len) == proj_text_memory.shape[1]

                outputs_obj_class = torch.einsum('bcd,bed->bce', hs_o[lvl] + self.bias_obj_a, obj_text) + self.bias_c
                outputs_obj_classes.append(outputs_obj_class)
                outputs_verb_class = torch.einsum('bcd,bed->bce', hs_verb_dec[lvl]+ self.bias_pred_a, pred_text) + self.bias_c
                outputs_verb_classes.append(outputs_verb_class)
                if self.subject_class:
                    outputs_sub_class = torch.einsum('bcd,bed->bce', hs_h[lvl] + self.bias_obj_a, obj_text) + self.bias_c
                    outputs_sub_classes.append(outputs_sub_class)

            if self.subject_class:
                outputs_sub_class = torch.stack(outputs_sub_classes)
            outputs_verb_class = torch.stack(outputs_verb_classes)
            outputs_obj_class = torch.stack(outputs_obj_classes)
            outputs_sub_coord = torch.stack(outputs_sub_coords)
            outputs_obj_coord = torch.stack(outputs_obj_coords)

            out = {}
            if self.subject_class:
                out.update(
                    {
                        'pred_sub_logits': outputs_sub_class[-1], 'pred_obj_logits': outputs_obj_class[-1],
                        'pred_verb_logits': outputs_verb_class[-1], 'pred_sub_boxes': outputs_sub_coord[-1],
                        'pred_obj_boxes': outputs_obj_coord[-1],
                        # 'verb_decoder_out': hs_verb_dec[-1], # this is to calculate uniformity and alignment
                    }
                )
                if self.aux_loss:
                    # Using aux loss means that you will add loss to every intermidiate layer.
                    out['aux_outputs'] = self._set_aux_loss(outputs_obj_class = outputs_obj_class,
                                                            outputs_verb_class = outputs_verb_class,
                                                            outputs_sub_coord = outputs_sub_coord,
                                                            outputs_obj_coord = outputs_obj_coord,
                                                            outputs_sub_class = outputs_sub_class)
                # return out
            else:
                out.update(
                    {
                        'pred_obj_logits': outputs_obj_class[-1], 'pred_verb_logits': outputs_verb_class[-1],
                        'pred_sub_boxes': outputs_sub_coord[-1], 'pred_obj_boxes': outputs_obj_coord[-1]
                    }
                )
                if self.aux_loss:
                    # Using aux loss means that you will add loss to every intermidiate layer.
                    out['aux_outputs'] = self._set_aux_loss(outputs_obj_class, outputs_verb_class,
                                                            outputs_sub_coord, outputs_obj_coord)
                # return out

            if self.pseudo_verb:
                if self.pseudo_verb_mode == "online":
                    ## Using online text_bf_fusion
                    # text_bf_fusion = memory_cache["text_memory_resized"]
                    text_bf_fusion = memory_cache["text_memory_bf_resize"]
                    verb_text_bf_fusion = text_bf_fusion[:,0][max_obj_text_len:(max_obj_text_len + max_pred_text_len)]
                    ## Distance metric 2: Euclidean sim
                    verb_text_len, text_dim = verb_text_bf_fusion.shape
                    text_bf_fusion_1 = verb_text_bf_fusion.repeat(1, verb_text_len).view(-1, text_dim)
                    text_bf_fusion_2 = verb_text_bf_fusion.repeat(verb_text_len, 1).view(-1, text_dim)
                    verb_sim = F.pairwise_distance(text_bf_fusion_1, text_bf_fusion_2, p = 2).view(verb_text_len, verb_text_len) # [num_verbs, hid_dim]
                    verb_sim = verb_sim.max(-1)[0].unsqueeze(dim = -1) - verb_sim
                elif self.pseudo_verb_mode == "offline":
                    ## Using offline text(768dim or 1024) from Roberta
                    rel_text = kwargs['text'][0][1]
                    verb_text_bf_fusion = torch.stack([torch.from_numpy(self.rel_feature[rt]).to(memory_cache["text_memory_resized"].device) for rt in rel_text], dim = 0)
                    ## Distance metric 1: Cosine sim
                    verb_text_bf_fusion = F.normalize(verb_text_bf_fusion, p=2, dim=-1)
                    verb_sim = torch.einsum('ab,cb->ac', verb_text_bf_fusion, verb_text_bf_fusion)
                    # sim_thre = 0.9

                target_classes_verb = torch.cat([t['verb_labels'] for t in kwargs['targets']]) # [num_triplets, num_verbs]
                verb_sim_mask = target_classes_verb.unsqueeze(-1).repeat(1, 1, verb_sim.shape[-1]) # [num_triplets, num_verbs, num_verbs]
                target_verb_sim = (verb_sim_mask * verb_sim).sum(dim = 1) # [num_triplets, num_verbs]
                if target_classes_verb.shape[0] > 0:
                    target_verb_sim = target_verb_sim / target_verb_sim.max(-1)[0].unsqueeze(dim = -1)
                target_verb_sim[target_classes_verb.bool()] = 0 # set gt verb = 0

                ## Pseudo label selection by a threshold
                sim_thre = 0.3
                target_verb_sim = target_verb_sim * (target_verb_sim > sim_thre)
                ## Pseudo label selection by gaussian
                # One thre for one rel
                # sim_thre = target_verb_sim.mean(-1) + target_verb_sim.std(-1) * 2.0
                # target_verb_sim = target_verb_sim * (target_verb_sim > sim_thre.unsqueeze(-1))
                # One thre for all rels
                # sim_thre = target_verb_sim.mean() + target_verb_sim.std() * 1.0
                # target_verb_sim = target_verb_sim * (target_verb_sim > sim_thre)

                out.update({'target_verb_sim': target_verb_sim})
                if self.aux_loss:
                    for aux_idx, aux in enumerate(out['aux_outputs']):
                        aux.update({'target_verb_sim': target_verb_sim})

            if kwargs.get('return_verb_dec', False):
                out['verb_dec_out'] = hs_verb_dec[-1]  # (B, P, D) — last verb-decoder layer, for FrozenBackbone Z extraction
            return out


    @torch.jit.unused
    def _set_aux_loss(self, outputs_obj_class, outputs_verb_class, outputs_sub_coord, outputs_obj_coord, outputs_sub_class = None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if outputs_sub_class is None:
            return [{'pred_obj_logits': a, 'pred_verb_logits': b, 'pred_sub_boxes': c, 'pred_obj_boxes': d}
                    for a, b, c, d in zip(outputs_obj_class[:-1], outputs_verb_class[:-1],
                                        outputs_sub_coord[:-1], outputs_obj_coord[:-1])]
        else:
            return [{'pred_sub_logits':a, 'pred_obj_logits': b, 'pred_verb_logits': c, 'pred_sub_boxes': d, 'pred_obj_boxes': e}
                for a, b, c, d, e in zip(outputs_sub_class[:-1], outputs_obj_class[:-1], outputs_verb_class[:-1],
                                      outputs_sub_coord[:-1], outputs_obj_coord[:-1])]


class TemporalEncoder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        # 2-layer LSTM; each query slot is encoded independently (no cross-slot attention)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=2, batch_first=True, dropout=0.1)

    def forward(self, Z: torch.Tensor):
        # Z: (B, L, P, D) — verb-decoder slots for L observed frames
        B, L, P, D = Z.shape
        Z_flat = Z.permute(0, 2, 1, 3).reshape(B * P, L, D)  # (B*P, L, D)
        _, (h_n, c_n) = self.lstm(Z_flat)
        # h_n, c_n: (num_layers, B*P, D) — take last layer
        h_L = h_n[-1].reshape(B, P, D)
        c_L = c_n[-1].reshape(B, P, D)
        return h_L, c_L



class RecursiveForecastingHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.cell = nn.LSTMCell(d_model, d_model)
        # learnable first-step input; initialised to zeros
        self.start_emb = nn.Parameter(torch.zeros(d_model))

    def forward(self, h_L: torch.Tensor, c_L: torch.Tensor):
        # h_L, c_L: (B, P, D)
        B, P, D = h_L.shape
        h = h_L.reshape(B * P, D)
        c = c_L.reshape(B * P, D)
        inp = self.start_emb.expand(B * P, D)
        z_fore = {}
        for step in range(1, 8):  # always 7 steps — never change this to 4
            h, c = self.cell(inp, (h, c))
            inp = h  # autoregressive feed
            if step in {1, 3, 5, 7}:
                z_fore[step] = h.reshape(B, P, D)  # z_fore[h] used directly, no residual with h_L
        return z_fore  # {1: (B,P,D), 3:…, 5:…, 7:…}



class RLIP_ParSeDA_LSTM(nn.Module):
    """Naive video HOI baseline (comparison with HOI-DA).

    Wraps a frozen RLIP_ParSeDA backbone; only TemporalEncoder,
    RecursiveForecastingHead, and verb_clf are trainable.
    """

    # Tell engine.py to prepare text kwargs and call merge_batch_data before the forward.
    # The engine two-pass protocol (encode_and_save=True then False) is hijacked:
    # pass-1 does the real forward and returns outputs as "memory_cache";
    # pass-2 just returns that dict unchanged — the model runs only once.

    def __init__(self, backbone, num_verb_classes: int, num_frames: int,
                 freeze_temporal: bool = False, anticipation=True):
        super().__init__()
        # Freeze and lock backbone into eval mode permanently
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.hidden_dim = backbone.transformer.d_model
        self.num_frames = num_frames

        self.temporal_encoder = TemporalEncoder(self.hidden_dim)
        self.forecast_head = RecursiveForecastingHead(self.hidden_dim)
        self.anticipation = anticipation
        if not self.anticipation:
            self.forecast_head.requires_grad_(False)
        # shared classifier: detection present + all anticipation horizons
        self.verb_clf = nn.Linear(self.hidden_dim, num_verb_classes)
        self.horizons = [1, 3, 5, 7]

        # Cross-dataset linear probe: keep the temporal dynamics learnt on the source
        # dataset and re-learn only verb_clf. Object classification is cross-modal
        # (vis-text einsum), so it adapts to a new label space with no new parameters.
        self.freeze_temporal = freeze_temporal
        if freeze_temporal:
            for p in self.temporal_encoder.parameters():
                p.requires_grad = False
            for p in self.forecast_head.parameters():
                p.requires_grad = False

    @property
    def transformer(self):
        # Expose backbone's transformer so engine.py can access tokenizer/text_encoder for eval.
        return self.backbone.transformer

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # backbone always stays in eval regardless of outer .train()
        if self.freeze_temporal:
            # Frozen modules stay in eval so the LSTM's dropout does not inject noise
            # into the features the linear probe is fitted on.
            self.temporal_encoder.eval()
            self.forecast_head.eval()
        return self

    @torch.no_grad()
    def _run_backbone(self, samples, text):
        """Run frozen backbone over B*L frames simultaneously.

        text      : Training: [(merged_obj_text, merged_verb_text)] — transformer broadcasts.
                    Eval:     (text_attention_mask, text_memory, obj_pred_names_sums)
                              where text_memory.shape[1] = B — broadcast to B*L here.

        Returns verb_dec (B*L, P, self.hidden_dim), pred_sub_boxes (B*L, P, 4),
                pred_obj_boxes (B*L, P, 4), pred_obj_logits (B*L, P, C).
        """
        num = samples.tensors.shape[0]
        assert num%self.num_frames == 0, f"Batch size {num} must be divisible by num_frames {self.num_frames}"
        # In eval mode, text is a (mask, memory, sums) tuple prepared for B images.
        # Broadcast text_memory/mask to B*L so the transformer cross-attention matches.
        if isinstance(text, tuple):
            text_attn_mask, text_memory, obj_pred_names_sums = text
            if text_memory.shape[1] != num:
                # text_memory: (num_text, B, self.hidden_dim) → (num_text, B*L, self.hidden_dim)
                text_memory = text_memory.repeat(1, self.num_frames, 1)[:, :num]
                text_attn_mask = text_attn_mask.repeat(1, self.num_frames)[:, :num]
            text = (text_attn_mask, text_memory, obj_pred_names_sums)
        memory_cache = self.backbone(samples, encode_and_save=True, text=text)
        # samples is ignored by the decode branch but required as positional arg
        out = self.backbone(samples, memory_cache=memory_cache, encode_and_save=False,
                            return_verb_dec=True)
        return (out['verb_dec_out'],        # (B*L, P, D)
                out['pred_sub_boxes'],      # (B*L, P, 4)
                out['pred_obj_boxes'],      # (B*L, P, 4)
                out['pred_obj_logits'])     # (B*L, P, C)

    def forward(self, samples, targets=None, encode_and_save=True, memory_cache=None, **kwargs):
        if not encode_and_save:
            # Engine two-pass protocol: outputs from pass-1 come back as memory_cache.
            # The backbone has already run; just return the cached outputs dict.
            return memory_cache

        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)

        # text = [(merged_obj_text, merged_verb_text)] after merge_batch_data;
        # transformer's line-534 repeat handles broadcasting to all B*L frames.
        text = kwargs.get('text')

        # --- FrozenBackbone: all B*L frames in one forward pass ---
        verb_decoder_out, pred_sub_boxes_clip, pred_obj_boxes_clip, pred_obj_logits_clip = self._run_backbone(
            samples, text
        )
        # verb_decoder_out: (B*L, P, D)  where P = backbone.num_queries // 2

        num = verb_decoder_out.shape[0]
        bs=num//self.num_frames
        assert num%self.num_frames == 0, f"Backbone output batch size {num} must be divisible by num_frames {self.num_frames}"

        # --- TemporalEncoder: aggregate L frames per slot ---
        verb_decoder_out = verb_decoder_out.reshape(bs, self.num_frames, -1, self.hidden_dim)          # (B, L, P, D)
        h_last, c_last = self.temporal_encoder(verb_decoder_out)           # both (B, P, D)

        # Detection verb logits from boundary temporal representation
        det_verb_logits = self.verb_clf(h_last)          # (B, P, num_verbs)

        # Last-frame backbone outputs for spatial matching.
        # Frame l of batch item b is at index b*L + l in the B*L batch.
        last_idx = torch.arange(bs, device=verb_decoder_out.device) * self.num_frames + (self.num_frames - 1)
        sub_boxes_last  = pred_sub_boxes_clip[last_idx]      # (B, P, 4)
        obj_boxes_last  = pred_obj_boxes_clip[last_idx]      # (B, P, 4)
        obj_logits_last = pred_obj_logits_clip[last_idx]     # (B, P, C)

        # Replicate last-frame predictions L times → (B, L*P, …) for HungarianMatcherClip
        def _rep(t: torch.Tensor) -> torch.Tensor:
            # t: (B, P, K) → (B, L*P, K);  layout matches view(B, L, P, K)
            return t.unsqueeze(1).expand(-1, self.num_frames, -1, -1).flatten(1,2)

        outputs = {
            'pred_sub_boxes':   _rep(sub_boxes_last),
            'pred_obj_boxes':   _rep(obj_boxes_last),
            'pred_obj_logits':  _rep(obj_logits_last),
            'pred_verb_logits': _rep(det_verb_logits),
        }

        if not self.anticipation:
            return outputs

        # --- RecursiveForecastingHead ---
        z_fore = self.forecast_head(h_last, c_last)         # {1:(B,P,D), 3:…, 5:…, 7:…}
        ant_verb_logits = {h: self.verb_clf(z_fore[h]) for h in self.horizons}

        # Stack horizons → (B, 4*P, num_verbs) expected by SetCriterionHOI / HungarianMatcherClip
        outputs['anticipation_verb_logits'] = torch.cat(
            [ant_verb_logits[h] for h in self.horizons], dim=1
        )

        # Return outputs as "memory_cache" for the engine's two-pass protocol
        return outputs



class QPIC(nn.Module):
    def __init__(self, backbone, transformer, num_obj_classes, num_verb_classes, num_queries, aux_loss=False, num_frames=1):
        super().__init__()
        self.num_queries = num_queries
        self.num_frames = num_frames
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.obj_class_embed = nn.Linear(hidden_dim, num_obj_classes + 1)
        self.verb_class_embed = nn.Linear(hidden_dim, num_verb_classes)
        # self.obj_class_embed = MLP(hidden_dim, hidden_dim, num_obj_classes + 1, 3)
        # self.verb_class_embed = MLP(hidden_dim, hidden_dim, num_verb_classes, 3)
        self.sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        num_channels = backbone.num_channels
        if isinstance(num_channels, (list, tuple)):
            num_channels = num_channels[-1]
        self.input_proj = nn.Conv2d(num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone
        self.aux_loss = aux_loss

    def forward(self, samples: NestedTensor, **kwarg):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)
        # features: [features_tensor from layer4,]
        # pos: [pos embedding for features from layer4, ]
        #      layer4 pos embedding shape like: [2, 256, 18, 25]

        src, mask = features[-1].decompose()
        assert mask is not None
        hs = self.transformer(self.input_proj(src), mask, self.query_embed.weight, pos[-1])[0]
        # self.transformer return decoder info and memory
        # hs: tensor [6, 2, 100, 256]  6 is the #decoder_layers

        if self.num_frames > 1:
            layers, batch_frames, queries, hidden_dim = hs.shape
            hs = hs.reshape(layers, batch_frames // self.num_frames, self.num_frames * queries, hidden_dim)

        outputs_obj_class = self.obj_class_embed(hs)
        outputs_verb_class = self.verb_class_embed(hs)
        outputs_sub_coord = self.sub_bbox_embed(hs).sigmoid()
        outputs_obj_coord = self.obj_bbox_embed(hs).sigmoid()
        out = {'pred_obj_logits': outputs_obj_class[-1], 'pred_verb_logits': outputs_verb_class[-1],
               'pred_sub_boxes': outputs_sub_coord[-1], 'pred_obj_boxes': outputs_obj_coord[-1]}
        if self.aux_loss:
            # Using aux loss means that you will add loss to every intermidiate layer.
            out['aux_outputs'] = self._set_aux_loss(outputs_obj_class, outputs_verb_class,
                                                    outputs_sub_coord, outputs_obj_coord)
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_obj_class, outputs_verb_class, outputs_sub_coord, outputs_obj_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_obj_logits': a, 'pred_verb_logits': b, 'pred_sub_boxes': c, 'pred_obj_boxes': d}
                for a, b, c, d in zip(outputs_obj_class[:-1], outputs_verb_class[:-1],
                                      outputs_sub_coord[:-1], outputs_obj_coord[:-1])]



class QPIC_LSTM(nn.Module):
    """Naive video HOI baseline on top of a frozen QPIC image model.

    Counterpart of RLIP_ParSeDA_LSTM for the plain (text-free) QPIC backbone.
    Only TemporalEncoder, RecursiveForecastingHead and verb_clf are trainable.

    Unlike RLIP_ParSeDA_LSTM this model needs no encode_and_save protocol: QPIC
    runs in a single pass and takes no text input, so engine.py calls it directly.
    """

    def __init__(self, backbone, num_verb_classes: int, num_frames: int,
                 freeze_temporal: bool = False, train_obj_clf: bool = False, anticipation=True):
        super().__init__()
        # `backbone` is a full QPIC instance; freeze it and lock it into eval mode.
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.hidden_dim = backbone.transformer.d_model
        self.num_frames = num_frames

        self.temporal_encoder = TemporalEncoder(self.hidden_dim)
        self.forecast_head = RecursiveForecastingHead(self.hidden_dim)
        self.anticipation = anticipation
        if not self.anticipation:
            self.forecast_head.requires_grad_(False)
        # shared classifier: detection present + all anticipation horizons
        self.verb_clf = nn.Linear(self.hidden_dim, num_verb_classes)
        self.horizons = [1, 3, 5, 7]

        # Cross-dataset linear probe: keep the temporal dynamics learnt on the source
        # dataset and re-learn only the classifier heads.
        self.freeze_temporal = freeze_temporal
        if freeze_temporal:
            for p in self.temporal_encoder.parameters():
                p.requires_grad = False
            for p in self.forecast_head.parameters():
                p.requires_grad = False

        # Unlike RLIP's cross-modal head, obj_class_embed is a fixed-width Linear whose
        # output dimension is the source label space. Transferring to a dataset with a
        # different object vocabulary requires re-learning it, so un-freeze it back out
        # of the otherwise frozen backbone. Its input (dec_out) stays detached, so the
        # gradient reaches this head only — the rest of the backbone is untouched.
        self.train_obj_clf = train_obj_clf
        if train_obj_clf:
            for p in self.backbone.obj_class_embed.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # backbone always stays in eval regardless of outer .train()
        if self.freeze_temporal:
            # Frozen modules stay in eval so the LSTM's dropout does not inject noise
            # into the features the linear probe is fitted on.
            self.temporal_encoder.eval()
            self.forecast_head.eval()
        return self

    @torch.no_grad()
    def _run_backbone(self, samples: NestedTensor):
        """Run the frozen QPIC over all B*L frames at once.

        Inlines QPIC.forward (minus its verb head) so that QPIC itself stays
        untouched. Returns dec_out (B*L, Q, D) plus the frozen per-frame box outputs.
        The object head is deliberately left out — it runs outside no_grad in forward()
        so it can be trained when transferring to a new object vocabulary.
        """
        b = self.backbone
        features, pos = b.backbone(samples)
        src, mask = features[-1].decompose()
        assert mask is not None
        hs = b.transformer(b.input_proj(src), mask, b.query_embed.weight, pos[-1])[0]
        dec_out = hs[-1]                                # (B*L, Q, D) last decoder layer
        return (dec_out,
                b.sub_bbox_embed(dec_out).sigmoid(),    # (B*L, Q, 4)
                b.obj_bbox_embed(dec_out).sigmoid())    # (B*L, Q, 4)

    def forward(self, samples: NestedTensor, **kwargs):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)

        # --- FrozenBackbone: all B*L frames in one forward pass ---
        dec_out, sub_boxes, obj_boxes = self._run_backbone(samples)
        # dec_out is detached (produced under no_grad), so this only ever back-props
        # into obj_class_embed itself — and only when train_obj_clf un-froze it.
        obj_logits = self.backbone.obj_class_embed(dec_out)   # (B*L, Q, num_obj+1)

        num, num_queries, _ = dec_out.shape
        assert num % self.num_frames == 0, \
            f"Backbone output batch size {num} must be divisible by num_frames {self.num_frames}"
        bs = num // self.num_frames

        # --- TemporalEncoder: aggregate L frames per query slot ---
        Z = dec_out.reshape(bs, self.num_frames, num_queries, self.hidden_dim)   # (B, L, Q, D)
        h_last, c_last = self.temporal_encoder(Z)                                # both (B, Q, D)

        det_verb_logits = self.verb_clf(h_last)                                  # (B, Q, num_verbs)

        def _flat(t: torch.Tensor) -> torch.Tensor:
            # (B*L, Q, K) → (B, L*Q, K); layout matches HungarianMatcherClip's view(B, L, Q, K)
            return t.reshape(bs, self.num_frames * num_queries, -1)

        def _rep(t: torch.Tensor) -> torch.Tensor:
            # (B, Q, K) → (B, L*Q, K); the clip-level verb prediction repeated per frame
            return t.unsqueeze(1).expand(-1, self.num_frames, -1, -1).flatten(1, 2)

        outputs = {
            # boxes / object classes stay per-frame, exactly as QPIC predicts them
            'pred_sub_boxes':   _flat(sub_boxes),
            'pred_obj_boxes':   _flat(obj_boxes),
            'pred_obj_logits':  _flat(obj_logits),
            'pred_verb_logits': _rep(det_verb_logits),
        }

        if not self.anticipation:
            return outputs

        # --- RecursiveForecastingHead ---
        z_fore = self.forecast_head(h_last, c_last)      # {1:(B,Q,D), 3:…, 5:…, 7:…}
        # Stack horizons → (B, 4*Q, num_verbs) expected by SetCriterionHOI / HungarianMatcherClip
        outputs['anticipation_verb_logits'] = torch.cat(
            [self.verb_clf(z_fore[h]) for h in self.horizons], dim=1
        )
        return outputs



class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class SetCriterionHOI(nn.Module):
    def __init__(self, num_obj_classes, num_queries, num_verb_classes, matcher, weight_dict, 
                       eos_coef, losses, verb_loss_type, obj_loss_type = 'cross_entropy', temperature = 0.07, 
                       matching_symmetric = True, RLIP_ParSe = False, subject_class = False, use_no_verb_token = False, 
                       giou_verb_label = False, verb_curing = False, pseudo_verb = False, triplet_filtering = False,
                       naive_obj_smooth = 0, naive_verb_smooth = 0, args=None):
        super().__init__()

        assert verb_loss_type in ['weighted_bce', 'focal', 'focal_without_sigmoid', 'focal_bce', 'asymmetric_bce', 'CB_focal_bce','bce', 'cross_modal_matching']
        assert obj_loss_type in ['cross_entropy', 'cross_modal_matching', 'cross_entropy_with_tem', 'cross_entropy_with_tem_focal',
                                 'cross_entropy_symmetric']
        print('verb_loss_type:', verb_loss_type, ';', 'obj_loss_type:', obj_loss_type)
        self.num_obj_classes = num_obj_classes
        self.num_queries = num_queries
        self.num_verb_classes = num_verb_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_obj_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)
        self.verb_loss_type = verb_loss_type
        self.obj_loss_type = obj_loss_type
        self.temperature = temperature
        self.matching_symmetric = matching_symmetric
        self.RLIP_ParSe = RLIP_ParSe
        self.subject_class = subject_class
        self.use_no_verb_token = use_no_verb_token
        self.giou_verb_label = giou_verb_label
        if self.giou_verb_label:
            assert verb_loss_type == 'focal' and obj_loss_type == 'cross_entropy'
        self.pseudo_verb = pseudo_verb
        self.verb_curing = verb_curing
        if self.giou_verb_label:
            assert verb_loss_type == 'focal'
        if self.verb_curing:
            assert verb_loss_type == 'focal'
        self.triplet_filtering = triplet_filtering
        if self.triplet_filtering:
            assert self.subject_class # To make sure that we are using VG with subject classes
        self.naive_verb_smooth = naive_verb_smooth
        self.naive_obj_smooth = naive_obj_smooth
        assert ((self.naive_verb_smooth > 0) and self.giou_verb_label) is not True
        print('Use naive_obj_smooth?', self.naive_obj_smooth)
        print('Use naive_verb_smooth?', self.naive_verb_smooth)
        print('Use pseudo_verb?', self.pseudo_verb)
        print('Use verb_curing?', self.verb_curing)
        print('Use triplet_filtering?', self.triplet_filtering)

        if self.verb_loss_type in ('CB_focal_bce', 'weighted_bce'):
            samples = np.load('datasets/priors/hico_verb_samples.npz')['matrices']
            self.register_buffer('samples', torch.tensor(samples).float())
            self.img_num_hico = 37536
            self.query_num = 100
            self.register_buffer('bce_weight', self.BCE_weight())

        self.verb_tagger = getattr(args, 'verb_tagger', False)
        self.sample_mode = getattr(args, 'sample_mode', 'frame')
        self.clip_num_frames = getattr(args, 'max_length', 1)
        self.detection_frame_weighting = getattr(args, 'detection_frame_weighting', 'uniform')
        self.detection_frame_weight_power = getattr(args, 'detection_frame_weight_power', 1.0)
        detection_frame_weights = build_temporal_frame_weights(
            max(self.clip_num_frames, 1),
            weighting=self.detection_frame_weighting,
            power=self.detection_frame_weight_power,
        ) * max(self.clip_num_frames, 1)
        self.register_buffer('detection_frame_weights', detection_frame_weights)
    
    def BCE_weight(self,):
        total_num = self.img_num_hico * self.query_num
        pos_verb_samples = self.samples
        neg_verb_samples = total_num - pos_verb_samples
        pos_verb_w = torch.ones(self.samples.shape)
        neg_verb_w = torch.sqrt(pos_verb_samples) / torch.sqrt(neg_verb_samples)
        return torch.stack((pos_verb_w, neg_verb_w), dim = 1)

    def _has_temporal_detection_weights(self, num_queries):
        return (
            self.sample_mode != 'frame'
            and self.clip_num_frames > 1
            and num_queries % self.clip_num_frames == 0
        )

    def _get_query_frame_weights(self, num_queries, batch_size, device):
        if not self._has_temporal_detection_weights(num_queries):
            return None
        queries_per_frame = num_queries // self.clip_num_frames
        frame_weights = self.detection_frame_weights.to(device)
        query_weights = frame_weights.repeat_interleave(queries_per_frame)
        return query_weights.unsqueeze(0).expand(batch_size, -1)

    def _get_matched_query_frame_weights(self, indices, num_queries, batch_size, device):
        query_weights = self._get_query_frame_weights(num_queries, batch_size, device)
        if query_weights is None:
            return None
        idx = self._get_src_permutation_idx(indices)
        if idx[0] is None:
            return None
        return query_weights[idx]

    def _weighted_mean(self, values, weights, eps=1e-6):
        if weights is None:
            return values.mean()
        return (values * weights).sum() / weights.sum().clamp_min(eps)

    def _weighted_normalized_sum(self, values, normalizer, weights, eps=1e-6):
        if weights is None:
            return values.sum() / normalizer.sum().clamp_min(eps)
        return (values * weights).sum() / (normalizer * weights).sum().clamp_min(eps)

    def _broadcast_query_weights(self, query_weights, tensor):
        if query_weights is None:
            return None
        while query_weights.dim() < tensor.dim():
            query_weights = query_weights.unsqueeze(-1)
        return query_weights

    def loss_obj_labels(self, outputs, targets, indices, num_interactions, log=True, **kwargs):
        if self.obj_loss_type in ['cross_entropy', 'cross_entropy_with_tem', 'cross_entropy_with_tem_focal', \
                                  'cross_entropy_symmetric']:
            # This means that we are performing the pretraining.
            if self.subject_class:
                ### Calculate loss for objects
                if "with_tem" in self.obj_loss_type:
                    src_logits_obj = outputs['pred_obj_logits']/self.temperature
                else:
                    src_logits_obj = outputs['pred_obj_logits']
                query_weights_obj = self._get_query_frame_weights(
                    src_logits_obj.shape[1],
                    src_logits_obj.shape[0],
                    src_logits_obj.device,
                )
                obj_weight = torch.ones(src_logits_obj.shape[-1], device = src_logits_obj.device)
                obj_weight[-1] = self.eos_coef
                idx = self._get_src_permutation_idx(indices)
                # idx: a tuple (batch_idx, src_idx)
                target_classes_o_obj = torch.cat([t['obj_labels'][J] for t, (_, J) in zip(targets, indices)])
                target_classes = torch.full(src_logits_obj.shape[:2], src_logits_obj.shape[-1] - 1,
                                            dtype=torch.int64, device=src_logits_obj.device)
                # target_classes: init with a tensor of size src_logits_obj.shape[:2]
                #                 and filled with self.num_obj_classes (no object class)
                if target_classes_o_obj.shape[0] >= 0:
                    target_classes[idx] = target_classes_o_obj
                # fill the target_classes with the gt object classes
                if "focal" in self.obj_loss_type:
                    gamma = 2
                    # alpha = 0.5 # It won't work because every term is multiplied by an alpha.
                    logprobs = F.cross_entropy(src_logits_obj.transpose(1, 2), target_classes, reduction = 'none')
                    logprobs_weights = obj_weight[target_classes]
                    pt = torch.exp(-logprobs)
                    focal_loss = (1 - pt)**gamma * logprobs * logprobs_weights
                    loss_obj_ce = self._weighted_mean(focal_loss, query_weights_obj)
                elif "symmetric" in self.obj_loss_type:
                    obj_ce_terms = F.cross_entropy(
                        src_logits_obj.transpose(1, 2),
                        target_classes,
                        obj_weight,
                        reduction='none',
                    )
                    loss_obj_ce = self._weighted_normalized_sum(
                        obj_ce_terms,
                        obj_weight[target_classes],
                        query_weights_obj,
                    )
                    # RCE
                    pred = F.softmax(src_logits_obj, dim = -1)
                    pred = torch.clamp(pred, min = 1e-7, max = 1.0)
                    label_one_hot = torch.nn.functional.one_hot(target_classes, src_logits_obj.shape[-1]).float().to(src_logits_obj.device)
                    label_one_hot = torch.clamp(label_one_hot, min = 1e-4, max = 1.0)
                    loss_obj_rce = (-1*torch.sum(pred * torch.log(label_one_hot), dim = -1))

                    # Loss
                    # loss_obj_ce = 0.1 * loss_obj_ce + 1.0 * loss_obj_rce.mean()
                    loss_obj_ce = 6.0 * loss_obj_ce + 0.1 * self._weighted_mean(loss_obj_rce, query_weights_obj)

                else:
                    # if self.giou_verb_label:
                    #     _, cost_list = self.matcher(outputs, targets, return_cost = True) # cost_giou shape: [bs*num_queries, num_hoi]
                    #     cost_sub_giou, cost_obj_giou = cost_list[1]
                    #     cost_obj_giou = - cost_obj_giou
                    #     query_global = 0
                    #     target_global = 0
                    #     soft_gt_value = []
                    #     for t, (I, J) in zip(targets, indices):
                    #         soft_obj = ((cost_obj_giou[query_global + I, target_global + J]) + 1) / 2 # scale giou to the range from 0 to 1
                    #         assert ((soft_obj >= 0)&(soft_obj <= 1)).all()
                    #         soft_gt_value.append(soft_obj)
                    #         query_global += src_logits_obj.shape[1]
                    #         target_global += J.shape[0]
                    #     soft_gt_value = torch.cat(soft_gt_value)

                    #     target_logits_obj = generate_soft_label_cross_entropy(target_classes, target_classes_o_obj, 
                    #                                                           soft_gt_value, src_logits_obj, idx)
                    #     loss_obj_ce = - (F.log_softmax(src_logits_obj, dim = -1) * target_logits_obj * obj_weight).sum(dim = -1).mean()
                    # else:
                    if self.naive_obj_smooth > 0:
                        target_logits_obj = F.one_hot(target_classes, src_logits_obj.shape[-1]).float().to(src_logits_obj.device)
                        target_logits_obj = target_logits_obj * (1 - self.naive_obj_smooth + self.naive_obj_smooth/src_logits_obj.shape[-1]) + \
                                            (1 - target_logits_obj) * self.naive_obj_smooth/src_logits_obj.shape[-1]
                        # print(target_logits_obj.max(-1)[1], target_logits_obj.sum())
                        loss_obj_ce = - (F.log_softmax(src_logits_obj, dim = -1) * target_logits_obj * obj_weight).sum(dim = -1)
                        loss_obj_ce = self._weighted_normalized_sum(
                            loss_obj_ce,
                            obj_weight[target_classes],
                            query_weights_obj,
                        )
                        # This is significant, we do not use .mean(). Instead, we aggregate weights for all gt labels.
                        # Reference: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html#torch.nn.CrossEntropyLoss 
                    else:
                        obj_ce_terms = F.cross_entropy(
                            src_logits_obj.transpose(1, 2),
                            target_classes,
                            obj_weight,
                            reduction='none',
                        )
                        loss_obj_ce = self._weighted_normalized_sum(
                            obj_ce_terms,
                            obj_weight[target_classes],
                            query_weights_obj,
                        )
                

                ### Calculate loss for subjects
                if "with_tem" in self.obj_loss_type:
                    src_logits_sub = outputs['pred_sub_logits']/self.temperature
                else:
                    src_logits_sub = outputs['pred_sub_logits']
                query_weights_sub = self._get_query_frame_weights(
                    src_logits_sub.shape[1],
                    src_logits_sub.shape[0],
                    src_logits_sub.device,
                )
                sub_weight = torch.ones(src_logits_sub.shape[-1], device = src_logits_sub.device)
                sub_weight[-1] = self.eos_coef
                target_classes_o_sub = torch.cat([t['sub_labels'][J] for t, (_, J) in zip(targets, indices)])
                target_classes = torch.full(src_logits_sub.shape[:2], src_logits_sub.shape[-1] - 1,
                                            dtype=torch.int64, device=src_logits_sub.device)
                if target_classes_o_sub.shape[0] >= 0:
                    target_classes[idx] = target_classes_o_sub
                
                if "focal" in self.obj_loss_type:
                    gamma = 2
                    # alpha = 0.5 # It won't work because every term is multiplied by an alpha.
                    logprobs = F.cross_entropy(src_logits_sub.transpose(1, 2), target_classes, reduction = 'none')
                    logprobs_weights = sub_weight[target_classes]
                    pt = torch.exp(-logprobs)
                    focal_loss = (1 - pt)**gamma * logprobs * logprobs_weights
                    loss_sub_ce = self._weighted_mean(focal_loss, query_weights_sub)
                else:
                    # if self.giou_verb_label:
                    #     cost_sub_giou = - cost_sub_giou
                    #     query_global = 0
                    #     target_global = 0
                    #     soft_gt_value = []
                    #     for t, (I, J) in zip(targets, indices):
                    #         soft_sub = ((cost_sub_giou[query_global + I, target_global + J]) + 1) / 2 # scale giou to the range from 0 to 1
                    #         assert ((soft_sub >= 0)&(soft_sub <= 1)).all()
                    #         soft_gt_value.append(soft_sub)
                    #         query_global += src_logits_sub.shape[1]
                    #         target_global += J.shape[0]
                    #     soft_gt_value = torch.cat(soft_gt_value)
                    #     target_logits_sub = generate_soft_label_cross_entropy(target_classes, target_classes_o_sub, 
                    #                                                           soft_gt_value, src_logits_sub, idx)
                    #     loss_sub_ce = - (F.log_softmax(src_logits_sub, dim = -1) * target_logits_sub * sub_weight).sum(dim = -1).mean()
                    
                    # else:
                    if self.naive_obj_smooth > 0:
                        target_logits_sub = F.one_hot(target_classes, src_logits_sub.shape[-1]).float().to(src_logits_sub.device)
                        target_logits_sub = target_logits_sub * (1 - self.naive_obj_smooth + self.naive_obj_smooth/src_logits_sub.shape[-1]) + \
                                            (1 - target_logits_sub) * self.naive_obj_smooth/src_logits_sub.shape[-1]
                        # print(target_logits_sub.max(-1)[0], target_logits_sub.sum())
                        loss_sub_ce = - (F.log_softmax(src_logits_sub, dim = -1) * target_logits_sub * sub_weight).sum(dim = -1)
                        loss_sub_ce = self._weighted_normalized_sum(
                            loss_sub_ce,
                            sub_weight[target_classes],
                            query_weights_sub,
                        )
                        # This is significant, we do not use .mean(). Instead, we aggregate weights for all gt labels.
                        # Reference: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html#torch.nn.CrossEntropyLoss 
                    else:
                        sub_ce_terms = F.cross_entropy(
                            src_logits_sub.transpose(1, 2),
                            target_classes,
                            sub_weight,
                            reduction='none',
                        )
                        loss_sub_ce = self._weighted_normalized_sum(
                            sub_ce_terms,
                            sub_weight[target_classes],
                            query_weights_sub,
                        )
                
                losses = {'loss_obj_ce': loss_obj_ce + loss_sub_ce}
                # losses = {'loss_obj_ce': torch.tensor(0., device = src_logits_sub.device)}
                if log:
                    losses['obj_class_error'] = 100 - accuracy(src_logits_obj[idx], target_classes_o_obj)[0]
                    losses['sub_class_error'] = 100 - accuracy(src_logits_sub[idx], target_classes_o_sub)[0]
                return losses

            else:
                # hack implementation about 'cross_entropy_with_tem' and 'cross_entropy_with_tem_focal'
                assert self.obj_loss_type in ['cross_entropy', 'cross_entropy_with_tem']
                assert 'pred_obj_logits' in outputs
                if "with_tem" in self.obj_loss_type:
                    src_logits = outputs['pred_obj_logits'] / self.temperature
                else:
                    src_logits = outputs['pred_obj_logits']
                query_weights = self._get_query_frame_weights(
                    src_logits.shape[1],
                    src_logits.shape[0],
                    src_logits.device,
                )

                idx = self._get_src_permutation_idx(indices)
                # idx: a tuple (batch_idx, src_idx)
                target_classes_o = torch.cat([t['obj_labels'][J] for t, (_, J) in zip(targets, indices)])
                target_classes = torch.full(src_logits.shape[:2], src_logits.shape[-1] - 1, # self.num_obj_classes,
                                            dtype=torch.int64, device=src_logits.device)
                # target_classes: init with a tensor of size src_logits.shape[:2]
                #                 and filled with self.num_obj_classes (no object class)
                target_classes[idx] = target_classes_o
                # fill the target_classes with the gt object classes

                # print("src_logits " + str(src_logits.shape)) # [2, 100, 81]
                # print("target_classes " + str(target_classes.shape)) # [2, 100]
                # if self.giou_verb_label:
                #     _, cost_list = self.matcher(outputs, targets, return_cost = True) # cost_giou shape: [bs*num_queries, num_hoi]
                #     # cost_sub_giou, cost_obj_giou = cost_list[1]
                #     # cost_obj_giou = - cost_obj_giou
                #     cost_verb_class = - cost_list[4]
                #     query_global = 0
                #     target_global = 0
                #     soft_gt_value = []
                #     for t, (I, J) in zip(targets, indices):
                #         # soft_obj = ((cost_obj_giou[query_global + I, target_global + J]) + 1) / 2 # scale giou to the range from 0 to 1
                #         soft_obj = cost_verb_class[query_global + I, target_global + J] # scale giou to the range from 0 to 1
                #         assert ((soft_obj >= 0)&(soft_obj <= 1)).all()
                #         soft_gt_value.append(soft_obj)
                #         query_global += src_logits.shape[1]
                #         target_global += J.shape[0]
                #     soft_gt_value = torch.cat(soft_gt_value)

                #     target_logits_obj = generate_soft_label_cross_entropy(target_classes, target_classes_o, 
                #                                                           soft_gt_value, src_logits, idx)
                #     loss_obj_ce = - (F.log_softmax(src_logits, dim = -1) * target_logits_obj * self.empty_weight).sum(dim = -1).mean()
                # else:
                if self.naive_obj_smooth > 0:  #0
                    target_logits = F.one_hot(target_classes, src_logits.shape[-1]).float().to(src_logits.device)
                    target_logits = target_logits * (1 - self.naive_obj_smooth + self.naive_obj_smooth/src_logits.shape[-1]) + \
                                        (1 - target_logits) * self.naive_obj_smooth/src_logits.shape[-1]
                    loss_obj_ce = - (F.log_softmax(src_logits, dim = -1) * target_logits * self.empty_weight).sum(dim = -1)
                    loss_obj_ce = self._weighted_normalized_sum(
                        loss_obj_ce,
                        self.empty_weight[target_classes],
                        query_weights,
                    )
                    # This is significant, we do not use .mean(). Instead, we aggregate weights for all gt labels.
                    # Reference: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html#torch.nn.CrossEntropyLoss 
                else:
                    obj_ce_terms = F.cross_entropy(
                        src_logits.transpose(1, 2),
                        target_classes,
                        self.empty_weight,
                        reduction='none',
                    )
                    loss_obj_ce = self._weighted_normalized_sum(
                        obj_ce_terms,
                        self.empty_weight[target_classes],
                        query_weights,
                    )
                losses = {'loss_obj_ce': loss_obj_ce}

                if log:
                    losses['obj_class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
                
                return losses

        elif self.obj_loss_type == 'cross_modal_matching':
            if self.subject_class:
                loss_sub_matching = self._contrastive_align(outputs, targets, indices, text_type = 'sub')
                loss_obj_matching = self._contrastive_align(outputs, targets, indices, text_type = 'obj')
                losses = {'loss_sub_matching': loss_sub_matching,\
                        'loss_obj_matching': loss_obj_matching}
                if log:
                    idx = self._get_src_permutation_idx(indices)
                    # idx: a tuple (batch_idx, src_idx)
                    target_classes_obj = torch.cat([t['obj_labels'][J] for t, (_, J) in zip(targets, indices)])
                    target_classes_sub = torch.cat([t['sub_labels'][J] for t, (_, J) in zip(targets, indices)])
                    losses['obj_class_error'] = 100 - accuracy(outputs['pred_obj_logits'][idx], target_classes_obj)[0]
                    losses['sub_class_error'] = 100 - accuracy(outputs['pred_sub_logits'][idx], target_classes_sub)[0]
                return losses
            else:
                assert False
        else:
            assert False


    @torch.no_grad()
    def loss_obj_cardinality(self, outputs, targets, indices, num_interactions, **kwargs):
        pred_logits = outputs['pred_obj_logits'] # [2, 100, 81]
        # print('pred_logits' + str(pred_logits.shape))
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v['obj_labels']) for v in targets], device=device)
        # tgt_lengths: number of predicted objects 
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        # card_pred: number of true objects 
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        # l1_loss that takes the mean element-wise absolute value difference.
        
        losses = {'obj_cardinality_error': card_err}
        # print('tgt_lengths:'+str(tgt_lengths.shape)) # [2]
        # print('card_pred:'+str(card_pred.shape)) # [2]
        return losses

    def loss_verb_labels(self, outputs, targets, indices, num_interactions, **kwargs):
        if self.verb_loss_type in ['weighted_bce', 'focal', 'focal_bce', 'focal_without_sigmoid', 
                                   'asymmetric_bce', 'CB_focal_bce','bce']:
            assert 'pred_verb_logits' in outputs
            src_logits = outputs['pred_verb_logits']    # [2, 100, 117]
            anticipation_logits = outputs.get('anticipation_verb_logits', None)
            query_weights = self._get_query_frame_weights(
                src_logits.shape[1],
                src_logits.shape[0],
                src_logits.device,
            )
            idx = self._get_src_permutation_idx(indices)
            
            # for soft verb lables(False)
            if self.giou_verb_label:  # use giou to generate soft verb labels; False
                matcher_outputs = self.matcher(outputs, targets, return_cost = True)
                cost_list = matcher_outputs[-1] # cost_giou shape: [bs*num_queries, num_hoi]
                cost_giou = cost_list[0]
                #NOTE: add minus below
                #cost_giou = - cost_giou # the matching giou used in QPIC is negative
                # cost_bbox = cost_list[2]
                # cost_bbox = 4 - cost_bbox
                use_global_cost = torch.is_tensor(cost_giou)
                query_global = 0
                target_global = 0
                target_soft = []
                giou_iter = [None] * len(targets) if use_global_cost else cost_giou
                for giou, t, (I, J) in zip(giou_iter, targets, indices):
                    ## relation label v1: only GIoU is considered.
                    #soft_verb1 = ((cost_giou[query_global + I, target_global + J]) + 1) / 2 # scale giou to the range from 0 to 1
                    if use_global_cost:
                        soft_verb = ((-cost_giou[query_global + I, target_global + J]) + 1) / 2
                        target_width = t['verb_labels'].shape[0]
                    else:
                        soft_verb = ((-giou[I, J]) + 1) / 2
                        target_width = giou.shape[1]
                    ## relation label v2: GIoU and l1 bbox are jointly considered.
                    # soft_verb = ((cost_bbox[query_global + I, target_global + J])/4 + \
                    #             ((cost_giou[query_global + I, target_global + J]) + 1) / 2) / 2
                    ## relation label v3: GIoU and obj_cls are jointly considered.
                    # if len(cost_list) == 7:
                    #     cost_sub_cls = - cost_list[5]
                    #     cost_obj_cls = - cost_list[6]
                    #     if cost_obj_cls.shape[1] == 0:
                    #         soft_verb = torch.ones_like(J, device = src_logits.device)
                    #     else:
                    #         cost_cls = torch.stack((cost_sub_cls, cost_obj_cls), dim = 0).min(0)[0]
                    #         soft_verb = (((cost_giou[query_global + I, target_global + J]) + 1)/2 + \
                    #                     cost_cls[query_global + I, target_global + J])/2
                    # elif len(cost_list) == 6:
                    #     cost_obj_cls = - cost_list[5]
                    #     if cost_obj_cls.shape[1] == 0:
                    #         soft_verb = torch.ones_like(J, device = src_logits.device)
                    #     else:
                    #         soft_verb = (((cost_giou[query_global + I, target_global + J]) + 1)/2 + \
                    #                     cost_obj_cls[query_global + I, target_global + J])/2

                    if ((soft_verb >= 0)&(soft_verb <= 1)).all().item() is False:
                        print(soft_verb)
                    assert ((soft_verb >= 0)&(soft_verb <= 1)).all()
                    if self.pseudo_verb:
                        assert 'target_verb_sim' in outputs.keys()
                        target_verb_sim = outputs['target_verb_sim']
                        # print((t['verb_labels'][J]>0).sum(), (target_verb_sim[target_global + J]>0).sum())
                        target_soft.append((t['verb_labels'][J] + target_verb_sim[target_global + J]) * soft_verb.unsqueeze(dim = -1))
                    else:
                        target_soft.append(t['verb_labels'][J] * soft_verb.unsqueeze(dim = -1))
                    query_global += src_logits.shape[1]
                    target_global += target_width
                target_classes_o = torch.cat(target_soft)
            elif self.naive_verb_smooth > 0:
                target_classes_o = torch.cat([t['verb_labels'][J] for t, (_, J) in zip(targets, indices)])
                # target_classes_o = target_classes_o * (1 - self.naive_verb_smooth + self.naive_verb_smooth/src_logits.shape[-1])
                target_classes_o = target_classes_o * (1 - self.naive_verb_smooth + self.naive_verb_smooth/src_logits.shape[-1]) + \
                                (1 - target_classes_o) * self.naive_verb_smooth / src_logits.shape[-1]
            else:  # True
                target_classes_o = torch.cat([t['verb_labels'][J] for t, (_, J) in zip(targets, indices)])   # [num_of_verbs, 117]
            if self.use_no_verb_token:   #False
                src_logits = src_logits[:, :, :src_logits.shape[2]-1]
            target_classes = torch.zeros_like(src_logits)   # src_logits: [b, num_queries, num_verb_classes]
            target_classes[idx] = target_classes_o
            # target_classes = torch.ones_like(src_logits)*57
            # target_classes = torch.full(src_logits, self.num_verb_classes,
            #                             dtype=torch.int64, device=src_logits.device)

            if self.verb_loss_type == 'bce':
                loss_verb_ce = F.binary_cross_entropy_with_logits(
                    src_logits,
                    target_classes,
                    reduction='none',
                ).mean(dim=-1)
                loss_verb_ce = self._weighted_mean(loss_verb_ce, query_weights)
            elif self.verb_loss_type == 'focal':   #True
                src_logits = src_logits.sigmoid()
                if self.verb_curing:
                    src_logits = src_logits * outputs['curing_score']
                if self.giou_verb_label or self.naive_verb_smooth > 0:
                    loss_verb_ce = self._soft_neg_loss(src_logits, target_classes, query_weights=query_weights)
                else:
                    loss_verb_ce = self._neg_loss(src_logits, target_classes, query_weights=query_weights)
                    #loss_verb_ce = 0.0 * src_logits.sum() 
            elif self.verb_loss_type == 'focal_without_sigmoid':
                loss_verb_ce = self._neg_loss(src_logits, target_classes, query_weights=query_weights)
            elif self.verb_loss_type == 'focal_bce':
                src_logits = src_logits.sigmoid()
                loss_verb_ce = self._focal_bce(src_logits, target_classes, query_weights=query_weights)
            elif self.verb_loss_type == 'asymmetric_bce':
                src_logits = src_logits.sigmoid()
                loss_verb_ce = self._asymmetric_bce(src_logits, target_classes, query_weights=query_weights)
            elif self.verb_loss_type == 'CB_focal_bce':
                src_logits = src_logits.sigmoid()
                loss_verb_ce = self._CB_focal_bce(src_logits, target_classes, query_weights=query_weights)
            elif self.verb_loss_type == 'weighted_bce':
                src_logits = src_logits.sigmoid()
                loss_verb_ce = self._weighted_bce(src_logits, target_classes, query_weights=query_weights)

            if 'pri_pred_verb_logits' in outputs:
                pri_src_logits = outputs['pri_pred_verb_logits']
                if self.verb_loss_type == 'bce':
                    pri_loss = F.binary_cross_entropy_with_logits(
                        pri_src_logits,
                        target_classes,
                        reduction='none',
                    ).mean(dim=-1)
                    loss_verb_ce += self._weighted_mean(pri_loss, query_weights)
                elif self.verb_loss_type == 'focal':
                    pri_src_logits = pri_src_logits.sigmoid()
                    loss_verb_ce += self._neg_loss(pri_src_logits, target_classes, query_weights=query_weights)
            if anticipation_logits is not None:
                assert 'indices_future' in kwargs.keys()
                indices_future = kwargs['indices_future']
                idx_future = self._get_src_permutation_idx(indices_future)
                anticipation_classes = torch.zeros_like(anticipation_logits)
                if idx_future[0] is not None:   # valid anticipation gts in the batch
                    anticipation_classes_o = [t['verb_labels_future'][J] for t, (_, J) in zip(targets, indices_future) if 'verb_labels_future' in t]
                    anticipation_classes_o = torch.cat(anticipation_classes_o)   # [num_of_verbs, 117]
                    anticipation_classes[idx_future] = anticipation_classes_o
                #else:
                #    raise ValueError
                anticipation_logits = anticipation_logits.sigmoid()
                anticipation_classes = anticipation_classes.chunk(4, dim=1)  # split into future horizons 1,3,5,7
                anticipation_logits = anticipation_logits.chunk(4, dim=1)
                
                loss_verb_anticipaiton = {}
                future_horizons = [1,3,5,7]
                #future_valid=torch.tensor([len(t['future']) for t in targets], device=anticipation_logits[0].device)
                future_valid=torch.tensor([max(t['future']) if 'future' in t.keys() else 0 for t in targets], device=anticipation_logits[0].device)
                
                for f, l, t in zip(future_horizons, anticipation_logits, anticipation_classes):
                    keep_indices=future_valid>=f
                    assert not t[~keep_indices].any(), "invalid horizons must have no verb labels"
                    l=l[keep_indices]
                    t=t[keep_indices]

                    if len(t) > 0:
                        loss_verb_anticipaiton[f'loss_verb_ce_f{f}']=self._neg_loss(l, t)
                    else:
                        loss_verb_anticipaiton[f'loss_verb_ce_f{f}']= 0.0 * l.sum()   # dummy loss

                losses = {'loss_verb_ce': loss_verb_ce, **loss_verb_anticipaiton}
            else:
                losses = {'loss_verb_ce': loss_verb_ce}
            return losses
        
        elif self.verb_loss_type in ['cross_modal_matching']:
            loss_verb_matching = self._contrastive_align(outputs, targets, indices, text_type = 'verb')
            losses = {'loss_verb_matching': loss_verb_matching}
            return losses
        else:
            assert False
    
    def loss_verb_tagger(self, outputs, targets, indices, num_interactions, log=True):
        '''
        This is the reconstruction loss for RLIP-ParSe Verb Tagger.
        :param indices: by default, it is 'None'.
        '''
        assert indices == None
        device = outputs['pred_verb_logits'].device

        pair_num_list = [v["sub_boxes"].shape[0] for v in targets]
        pair_idx_list = np.cumsum(pair_num_list)
        pair_idx_list = [0,] + list(pair_idx_list)
        tgt_sub_bbox = torch.cat([v["sub_boxes"] for v in targets])  # x1, y1, x2, y2
        tgt_obj_bbox = torch.cat([v["obj_boxes"] for v in targets])  # x1, y1, x2, y2

        label_bs_idx = torch.cat([torch.tensor([i,]*v["sub_labels"].shape[0], dtype=torch.int64) for i,v in enumerate(targets)]).to(device=device)
        label_query_idx = torch.cat([torch.tensor(range(0, v["sub_labels"].shape[0]), dtype=torch.int64) for v in targets]).to(device=device)
        assert label_bs_idx.shape == label_query_idx.shape
        assert 'pred_verb_logits' in outputs and 'pred_sub_logits' in outputs and 'pred_obj_logits' in outputs and 'pred_sub_boxes' in outputs and 'pred_obj_boxes' in outputs
        src_logits = outputs['pred_verb_logits'][label_bs_idx, label_query_idx]
        src_logits_sub = outputs['pred_sub_logits'][label_bs_idx, label_query_idx]
        src_logits_obj = outputs['pred_obj_logits'][label_bs_idx, label_query_idx]
        src_sub_boxes = outputs['pred_sub_boxes'][label_bs_idx, label_query_idx]
        src_obj_boxes = outputs['pred_obj_boxes'][label_bs_idx, label_query_idx]
        
        target_classes = torch.cat([t['verb_labels'] for t in targets])
        target_classes_s = torch.cat([t['sub_labels'] for t in targets])
        target_classes_o = torch.cat([t['obj_labels'] for t in targets])
        target_sub_boxes = torch.cat([t['sub_boxes'] for t in targets])
        target_obj_boxes = torch.cat([t['obj_boxes'] for t in targets])

        ### Loss for subjects and objects
        losses = {}
        # Loss for bbox localization
        exist_obj_boxes = (target_obj_boxes != 0).any(dim=1)
        if src_sub_boxes.shape[0] == 0:
            losses['loss_sub_bbox'] = src_sub_boxes.sum()
            losses['loss_obj_bbox'] = src_obj_boxes.sum()
            losses['loss_sub_giou'] = src_sub_boxes.sum()
            losses['loss_obj_giou'] = src_obj_boxes.sum()
        else:
            loss_sub_bbox = F.l1_loss(src_sub_boxes, target_sub_boxes, reduction='none')
            loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
            losses['loss_sub_bbox'] = loss_sub_bbox.sum() / num_interactions
            losses['loss_obj_bbox'] = (loss_obj_bbox * exist_obj_boxes.unsqueeze(1)).sum() / (exist_obj_boxes.sum() + 1e-4)
            # print(src_sub_boxes)
            loss_sub_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_sub_boxes),
                                                               box_cxcywh_to_xyxy(target_sub_boxes)))
            loss_obj_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_obj_boxes),
                                                               box_cxcywh_to_xyxy(target_obj_boxes)))
            losses['loss_sub_giou'] = loss_sub_giou.sum() / num_interactions
            losses['loss_obj_giou'] = (loss_obj_giou * exist_obj_boxes).sum() / (exist_obj_boxes.sum() + 1e-4)
        
        # Loss for bbox classes
        if src_logits_obj.shape[0] > 0:
            obj_weight = torch.ones(src_logits_obj.shape[-1], device = src_logits_obj.device)
            obj_weight[-1] = self.eos_coef
            loss_obj_ce = F.cross_entropy(src_logits_obj, target_classes_o, obj_weight)

            sub_weight = torch.ones(src_logits_sub.shape[-1], device = src_logits_sub.device)
            sub_weight[-1] = self.eos_coef
            loss_sub_ce = F.cross_entropy(src_logits_sub, target_classes_s, sub_weight)

            losses['loss_obj_ce'] = loss_obj_ce + loss_sub_ce
        else:
            losses['loss_obj_ce'] = torch.tensor(0).to(device = src_logits_obj.device)

        if log:
            losses['obj_class_error'] = 100 - accuracy(src_logits_obj, target_classes_o)[0]
            losses['sub_class_error'] = 100 - accuracy(src_logits_sub, target_classes_s)[0]
        # losses['loss_obj_ce'] = torch.tensor(0).to(device=src_logits.deivce)
        

        ### Loss for verbs
        if self.verb_loss_type == 'bce':
            loss_verb_ce = F.binary_cross_entropy_with_logits(src_logits, target_classes)
        elif self.verb_loss_type == 'focal':
            src_logits = src_logits.sigmoid()
            loss_verb_ce = self._neg_loss(src_logits, target_classes)

        losses['loss_verb_ce'] = loss_verb_ce

        return losses

    def loss_masked_entity_modeling(self, outputs, targets, indices, num_interactions):
        # Version 4 reconstruction modeling.
        out_dict = {}
        loss_recon_labels = self.loss_obj_labels(outputs['recon_stat'], targets, indices, num_interactions)
        loss_recon_boxes = self.loss_sub_obj_boxes(outputs['recon_stat'], targets, indices, num_interactions)
        out_dict.update(loss_recon_labels)
        out_dict.update(loss_recon_boxes)
        new_out_dict = {i + '_recon': j for i,j in out_dict.items()}
        return new_out_dict
        

    def loss_gt_verb_recon(self, outputs, targets, indices, num_interactions):
        assert 'pred_verb_logits' in outputs
        src_logits = outputs['pred_verb_logits'] # [2, 100, 117]
        semantic = outputs['semantic']
        hs = outputs['hs']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['verb_labels'][J] for t, (_, J) in zip(targets, indices)])
        # [num_of_verbs, 117]
        target_classes = torch.zeros_like(src_logits)
        target_classes[idx] = target_classes_o
        
        if self.verb_loss_type == 'bce':
            cls_loss = F.binary_cross_entropy_with_logits(src_logits, target_classes)
        elif self.verb_loss_type == 'focal':
            src_logits = src_logits.sigmoid()
            # self.check_0_1(verb_gt_recon, 'src_logits')
            cls_loss = self._neg_loss(src_logits, target_classes)
        
        # Loss for All queries
        loss_recon = torch.tensor(0., device = target_classes.device)
        semantic_norm = norm_tensor(semantic)
        hs_norm = norm_tensor(hs)
        cos_sim = torch.einsum('abd,cd->abc', hs_norm, semantic_norm)
        pos_loss = 1 - cos_sim
        neg_loss = torch.clamp(cos_sim - 0.1, min = 0)
        recon_loss = (pos_loss * target_classes + neg_loss * (1 - target_classes)).sum() / target_classes.sum()

        loss = cls_loss + recon_loss

        return {'loss_verb_gt_recon': loss}


    def loss_sub_obj_boxes(self, outputs, targets, indices, num_interactions, **kwargs):
        assert 'pred_sub_boxes' in outputs and 'pred_obj_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        matched_query_weights = self._get_matched_query_frame_weights(
            indices,
            outputs['pred_sub_boxes'].shape[1],
            outputs['pred_sub_boxes'].shape[0],
            outputs['pred_sub_boxes'].device,
        )

        src_sub_boxes = outputs['pred_sub_boxes'][idx] # shape like [5, 4] [6, 4]...
        # print(src_sub_boxes)
        src_obj_boxes = outputs['pred_obj_boxes'][idx]
        target_sub_boxes = torch.cat([t['sub_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        # print(target_sub_boxes)
        target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        exist_obj_boxes = (target_obj_boxes != 0).any(dim=1)

        losses = {}
        if src_sub_boxes.shape[0] == 0:
            losses['loss_sub_bbox'] = src_sub_boxes.sum()
            losses['loss_obj_bbox'] = src_obj_boxes.sum()
            losses['loss_sub_giou'] = src_sub_boxes.sum()
            losses['loss_obj_giou'] = src_obj_boxes.sum()
        else:
            loss_sub_bbox = F.l1_loss(src_sub_boxes, target_sub_boxes, reduction='none')
            loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
            if matched_query_weights is None:
                losses['loss_sub_bbox'] = loss_sub_bbox.sum() / num_interactions
                losses['loss_obj_bbox'] = (loss_obj_bbox * exist_obj_boxes.unsqueeze(1)).sum() / (exist_obj_boxes.sum() + 1e-4)
            else:
                losses['loss_sub_bbox'] = (
                    loss_sub_bbox.sum(dim=-1) * matched_query_weights
                ).sum() / matched_query_weights.sum().clamp_min(1e-4)
                obj_weights = matched_query_weights * exist_obj_boxes.float()
                losses['loss_obj_bbox'] = (
                    loss_obj_bbox.sum(dim=-1) * obj_weights
                ).sum() / obj_weights.sum().clamp_min(1e-4)
            loss_sub_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_sub_boxes),
                                                               box_cxcywh_to_xyxy(target_sub_boxes)))
            loss_obj_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_obj_boxes),
                                                               box_cxcywh_to_xyxy(target_obj_boxes)))
            if matched_query_weights is None:
                losses['loss_sub_giou'] = loss_sub_giou.sum() / num_interactions
                losses['loss_obj_giou'] = (loss_obj_giou * exist_obj_boxes).sum() / (exist_obj_boxes.sum() + 1e-4)
            else:
                losses['loss_sub_giou'] = (
                    loss_sub_giou * matched_query_weights
                ).sum() / matched_query_weights.sum().clamp_min(1e-4)
                obj_weights = matched_query_weights * exist_obj_boxes.float()
                losses['loss_obj_giou'] = (
                    loss_obj_giou * obj_weights
                ).sum() / obj_weights.sum().clamp_min(1e-4)
        
        return losses
    
    def loss_kl_divergence(self, outputs, targets, indices, num_interactions):
        if 'verb_kl_divergence' in outputs:
            kl_param = outputs['verb_kl_divergence']
            bs, num_queries, latentdim2 = kl_param.shape # 2, 100, 256*2
            verb_mu, verb_log_var = kl_param[:,:,:latentdim2//2], kl_param[:,:,latentdim2//2:]
            verb_var = torch.exp(verb_log_var)
            loss = -0.5 * (1 + verb_log_var - verb_mu*verb_mu - verb_var)
            loss = torch.mean(loss)
            
        else:
            assert False

        return {'loss_kl_divergence': loss}

    def cal_entropy_loss(self, log_var, latentdim, bound):
        cons_term = latentdim/2.*(math.log(2*math.pi) + 1.)
        ### The following line seems to be a mistake in my previous implementation
        # var_term = 0.5*torch.sum(log_var, dim = 1) 
        var_term = 0.5*torch.sum(log_var, dim = -1)
        avg_entropy = torch.mean(cons_term + var_term) 
        loss = torch.max(torch.Tensor((0, bound - avg_entropy)).to(avg_entropy.device))
        return loss

    def loss_entropy_bound(self, outputs, targets, indices, num_interactions):
        if 'verb_log_var' in outputs:
            log_var = outputs['verb_log_var']
            b, nq, latentdim = log_var.shape
            latentdim = latentdim//2
            verb_log_var, obj_class_log_var = log_var[...,:latentdim], log_var[...,latentdim:]
            loss = self.cal_entropy_loss(verb_log_var, latentdim, bound = 256) +\
                   self.cal_entropy_loss(obj_class_log_var, latentdim, bound = 256)
 
        elif 'masked_context_log_var' in outputs:
            masked_memory_log_var = outputs['masked_context_log_var']
            _, latentdim = masked_memory_log_var.shape

            # Entropy bound
            cons_term = latentdim/2.*(math.log(2*math.pi) + 1.)
            var_term = 0.5*torch.sum(masked_memory_log_var, dim = 1) # [all pixels with false masks in all batches,]
            pixel_avg_entropy = torch.mean(cons_term + var_term)
            
            loss = torch.max(torch.Tensor((0, 256 - pixel_avg_entropy))).to(pixel_avg_entropy.device)

        else:
            assert False

        return {'loss_entropy_bound': loss}

    
    def loss_verb_hm(self, outputs, targets, indices, num_interactions):
        pred_verb_hm, mask = outputs['verb_hm']
        neg_loss = 0.
        # mask shape [bs,c,h,w]
        for ind, t in enumerate(targets):
            gt_verb_hm = t['verb_hm']
            valid_1 = torch.sum(~mask[ind][:,:,0])
            valid_2 = torch.sum(~mask[ind][:,0,:])
            # interpolate input [bs,c,h,w]
            gt_verb_hm = F.interpolate(gt_verb_hm.unsqueeze(0), size = (valid_1, valid_2)).squeeze(0)

            neg_loss += self._neg_loss(pred_verb_hm[ind][:,:valid_1,:valid_2], gt_verb_hm)


        return {'loss_verb_hm': neg_loss}
    
    def loss_verb_threshold(self, outputs, targets, indices, num_interactions):
        assert 'pred_verb_logits' in outputs
        assert 'pred_verb_thr' in outputs
        src_logits = outputs['pred_verb_logits'] # [2, 100, 117]
        thr = outputs['pred_verb_thr'] # [2, 100, 117]

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['verb_labels'][J] for t, (_, J) in zip(targets, indices)])
        # [num_of_verbs, 117]
        target_classes = torch.zeros_like(src_logits)
        target_classes[idx] = target_classes_o  # [2, 100, 117]
        # target_classes = torch.ones_like(src_logits)*57
        # target_classes = torch.full(src_logits, self.num_verb_classes,
        #                             dtype=torch.int64, device=src_logits.device)

        sigma = torch.sigmoid(src_logits - thr)
        loss_verb_thr = self._neg_loss(sigma, target_classes, eps = 1e-6)

        return {'loss_verb_threshold': loss_verb_thr}


    def loss_semantic_similar(self, outputs, targets, indices, num_interactions):
        temperature = 0.05
        if 'semantic' in outputs and 'verb_verb_co' in outputs:
            # semantic = outputs['semantic_low'] # 117, 256
            semantic = outputs['semantic'] # 117, 256
            # verb_verb_co = outputs['verb_verb_co'] # 117, 117
            # verb_verb_co = outputs['joint_verb_verb_co'] # 117, 117
            # Symmetric cond prob
            verb_verb_co = outputs['verb_verb_co'] 
            verb_verb_co = verb_verb_co + verb_verb_co.T
            verb_verb_co = verb_verb_co / verb_verb_co.sum()

            norm_semantic = norm_tensor(semantic)
            # norm_semantic = semantic
            semantic_sim = torch.einsum('ab,cb->ac', norm_semantic, norm_semantic)  # 117, 117
            eye_mask = ~(torch.eye(verb_verb_co.shape[0], device = verb_verb_co.device) == 1)
            semantic_sim = semantic_sim[eye_mask]
            

            # normalize: make semantic_sim sum to 1
            # semantic_sim = semantic_sim

            # MSE loss
            # semantic_mse = F.mse_loss(semantic_sim, verb_verb_co, reduce = False)
            #     # w/ Relaxation
            # # relax_flag = verb_verb_co > 0.01   # 0.01:308; 0.02:97; 0.05:36; 0.1:13; 
            # # loss_sim = torch.sum(semantic_mse[relax_flag])
            #     # w/o Relaxation
            # loss_sim = torch.sum(semantic_mse)

            # KL loss
            # # verb_verb_co = verb_verb_co + verb_verb_co.T
            # semantic_sim = F.log_softmax(semantic_sim, dim = -1)
            # loss_sim = F.kl_div(semantic_sim, verb_verb_co, reduction = 'sum')
            # sum normalization KL
            # semantic_sim = torch.log(semantic_sim / semantic_sim.sum(dim = -1).unsqueeze(dim = -1))
            # loss_sim = F.kl_div(semantic_sim, verb_verb_co, reduction = 'sum')
            # KL loss with relaxation
            # semantic_sim = F.log_softmax(semantic_sim, dim = -1)
            # loss_sim = F.kl_div(semantic_sim, verb_verb_co, reduce = False)
            # loss_sim = (loss_sim[verb_verb_co>0.3]).sum()
            
            # KL loss for joint probability distribution
            # semantic_sim = F.log_softmax(semantic_sim.flatten())
            # loss_sim = F.kl_div(semantic_sim, verb_verb_co.flatten(), reduction = 'sum')
            # KL loss for joint probability distribution with eye mask
            semantic_sim = F.log_softmax(semantic_sim / temperature)
            loss_sim = F.kl_div(semantic_sim, verb_verb_co[eye_mask], reduction = 'sum')

            # semantic_sim_soft = F.softmax(semantic_sim / temperature)
            # semantic_sim_logsoft = F.log_softmax(semantic_sim / temperature)
            # loss_sim = (semantic_sim_soft * (semantic_sim_logsoft - (verb_verb_co[eye_mask]).log())).sum()

            #################### AAAI 2020 implementatioin ##################
            # semantic = outputs['semantic'] # 117, 256
            # verb_verb_co = outputs['verb_verb_co'] 
            # verb_verb_co = verb_verb_co + verb_verb_co.T
            # norm_semantic = norm_tensor(semantic)
            # semantic_sim = torch.einsum('ab,cb->ac', norm_semantic, norm_semantic) # # 117, 117
            # # MSE loss
            # semantic_mse = F.mse_loss(semantic_sim, verb_verb_co, reduce = False)
            #     # w/ Relaxation
            # relax_flag = verb_verb_co > 0.1   # 0.01:308; 0.02:97; 0.05:36; 0.1:13; 
            # loss_sim = torch.sum(semantic_mse[relax_flag])
            #     # w/o Relaxation
            # # loss_sim = torch.sum(semantic_mse)

        else:
            loss_sim = torch.tensor([0.], device = outputs['pred_obj_logits'].device).sum()

        return {'loss_semantic_similar': loss_sim}
    
    def _weighted_bce(self, pred, gt, eps = 1e-6, query_weights=None):
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        query_weights = self._broadcast_query_weights(query_weights, gt)

        neg_weights = self.bce_weight[:,1]

        loss = 0
        pred = torch.clamp(pred, eps, 1.-eps)
        pos_loss = torch.log(pred) * pos_inds
        neg_loss = torch.log(1 - pred) * neg_weights * neg_inds
        if query_weights is not None:
            pos_loss = pos_loss * query_weights
            neg_loss = neg_loss * query_weights

        num_pos  = pos_inds.float().sum() if query_weights is None else (pos_inds.float() * query_weights).sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum() 
        # It may appear to be nan, because there is -inf in torch.log(0)

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos

        return loss

    
    def _CB_focal_bce(self, pred, gt, eps = 1e-6, gamma = 2, alpha = 0.5, vol = 2, beta = 0.9999, query_weights=None):
        beta_weight = (1-beta) / (1 - torch.pow(beta, self.samples)) 
        beta_weight = beta_weight.unsqueeze(dim = 0).unsqueeze(dim = 0)

        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        query_weights = self._broadcast_query_weights(query_weights, gt)

        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pred = torch.clamp(pred, eps, 1.-eps)
        pos_loss = torch.log(pred) * torch.pow(1 - pred, gamma) * alpha * vol * pos_inds * beta_weight
        neg_loss = torch.log(1 - pred) * torch.pow(pred, gamma) * neg_weights * (1 - alpha) * vol * neg_inds * beta_weight
        if query_weights is not None:
            pos_loss = pos_loss * query_weights
            neg_loss = neg_loss * query_weights

        num_pos  = pos_inds.float().sum() if query_weights is None else (pos_inds.float() * query_weights).sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum() 
        # It may appear to be nan, because there is -inf in torch.log(0)

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos

        return loss



    def _asymmetric_bce(self, pred, gt, eps = 1e-6, gamma_pos = 0, gamma_neg = 3, m = 0.01, vol = 1, query_weights=None):
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        query_weights = self._broadcast_query_weights(query_weights, gt)

        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pred_p = torch.clamp(pred, min = eps, max = 1.)
        pos_loss = torch.log(pred_p) * torch.pow(1 - pred_p, gamma_pos) * vol * pos_inds
        pred_m = torch.clamp(pred - m, min = 0, max = 1. - eps)
        neg_loss = torch.log(1 - pred_m) * torch.pow(pred_m, gamma_neg) * neg_weights * vol * neg_inds
        if query_weights is not None:
            pos_loss = pos_loss * query_weights
            neg_loss = neg_loss * query_weights

        num_pos  = pos_inds.float().sum() if query_weights is None else (pos_inds.float() * query_weights).sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum() 
        # It may appear to be nan, because there is -inf in torch.log(0)

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos

        return loss

    
    def _focal_bce(self, pred, gt, eps = 1e-6, gamma = 2, alpha = 0.5, vol = 4, query_weights=None):
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        query_weights = self._broadcast_query_weights(query_weights, gt)

        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pred = torch.clamp(pred, eps, 1.-eps)
        pos_loss = torch.log(pred) * torch.pow(1 - pred, gamma) * alpha * vol * pos_inds
        neg_loss = torch.log(1 - pred) * torch.pow(pred, gamma) * neg_weights * (1 - alpha) * vol * neg_inds
        if query_weights is not None:
            pos_loss = pos_loss * query_weights
            neg_loss = neg_loss * query_weights

        num_pos  = pos_inds.float().sum() if query_weights is None else (pos_inds.float() * query_weights).sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum() 
        # It may appear to be nan, because there is -inf in torch.log(0)

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos

        return loss



    def _neg_loss(self, pred, gt, eps = 1e-6, query_weights=None):
        ''' Modified focal loss. Exactly the same as CornerNet.
          Runs faster and costs a little bit more memory
        '''
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        query_weights = self._broadcast_query_weights(query_weights, gt)

        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pred = torch.clamp(pred, eps, 1.-eps)
        pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
        neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
        if query_weights is not None:
            pos_loss = pos_loss * query_weights
            neg_loss = neg_loss * query_weights

        num_pos  = pos_inds.float().sum() if query_weights is None else (pos_inds.float() * query_weights).sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum() 
        # It may appear to be nan, because there is -inf in torch.log(0)

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos

        return loss
    
    def _soft_neg_loss(self, pred, gt, eps = 1e-6, beta = 2, query_weights=None):
        ''' Modified focal loss. Exactly the same as QFL.
        '''
        pos_inds = gt.gt(0).float()
        neg_inds = gt.eq(0).float()
        # print(pos_inds.sum(), neg_inds.sum())
        pred = torch.clamp(pred, eps, 1.-eps)
        loss = torch.pow(torch.abs(gt - pred), beta) * ((1 - gt) * torch.log(1 - pred) + gt * torch.log(pred))
        query_weights = self._broadcast_query_weights(query_weights, gt)
        if query_weights is not None:
            loss = loss * query_weights
            num_pos = (pos_inds.float() * query_weights).sum()
        else:
            num_pos = pos_inds.float().sum()
        if num_pos == 0:
            loss = - loss.sum()
        else:
            loss = - loss.sum() / num_pos

        return loss

    def _contrastive_align(self, outputs, targets, indices, text_type):
        '''
        indices: list of tensor tuples
        like [(tensor([ 5, 42, 51, 61]), tensor([2, 3, 0, 1])), (tensor([20]), tensor([0]))]
        '''
        assert self.use_no_verb_token == True  # The following implementation is based on this setting
        assert text_type in ['obj', 'sub', 'verb']
        logits_key = {'obj':'pred_obj_logits', 'sub':'pred_sub_logits', 'verb':'pred_verb_logits'}
        src_logits = outputs[logits_key[text_type]] / self.temperature

        if text_type in ['verb']:
            if sum([j.shape[0] for (_ , j) in indices]) > 0:
                idx = self._get_src_permutation_idx(indices)
                verb_labels = ()
                offset = 0
                global_idx = []
                max_text_len = max([v['verb_labels'].shape[1] for v in targets])
                max_len_tensor = None
                for t, (_, J) in zip(targets, indices):
                    # guard against squeeze_(dim = 0).unsqueeze_(dim = -1) operation
                    if t['verb_labels'].shape[0] > 0:
                        verb_labels += t['verb_labels'].split(1, dim = 0)
                        global_idx.append(J + offset)
                        offset += J.shape[0]
                    elif t['verb_labels'].shape[0] == 0 and t['verb_labels'].shape[1] == max_text_len:
                        # print('The sample with most verbs has zero triplets.')
                        max_len_tensor = torch.zeros((1, t['verb_labels'].shape[1]), device = t['verb_labels'].device)
                global_idx = torch.cat(global_idx)
                if max_len_tensor is not None:
                    verb_labels += (max_len_tensor,)
                for v in verb_labels:
                    v.squeeze_(dim = 0).unsqueeze_(dim = -1)
                tgt_verb_labels = pad_sequence(verb_labels).squeeze_(dim = -1).transpose(0, 1)
                if max_len_tensor is not None:
                    tgt_verb_labels = tgt_verb_labels[:tgt_verb_labels.shape[0]-1,:]
                # Pad the no_pred_token position of tgt_verb_labels to be 0, if self.no_pred_embedding is used in ParSeDETR
                zero_tensor = torch.zeros((tgt_verb_labels.shape[0], 1), device = tgt_verb_labels.device)
                tgt_verb_labels = torch.cat((tgt_verb_labels, zero_tensor), dim = 1)

                ############ The following setp is of GREAT importance ############
                ############ because we need to rearrange the order of the target labels before using positive_map[idx] = tgt_verb_labels.bool() ############
                tgt_verb_labels = tgt_verb_labels[global_idx]
                positive_map = torch.zeros(src_logits.shape, dtype=torch.bool).to(src_logits.device)
                # Replace the no_pred_token position of positive_map to be 1, if self.no_pred_embedding is used in ParSeDETR
                one_tensor = torch.ones((positive_map.shape[0], positive_map.shape[1]), device = positive_map.device)
                positive_map[:, :, positive_map.shape[2]-1] = one_tensor
                positive_map[idx] = tgt_verb_labels.bool()

            else:
                print('This batch (all samples) has zero triplets.')
                for t in targets:
                    if 'image_id' in t.keys():
                        print(f"image_id: {t['image_id']}")
                positive_map = torch.zeros(src_logits.shape, dtype=torch.bool).to(src_logits.device)

        elif text_type in ['obj', 'sub']:
            if sum([j.shape[0] for (_ , j) in indices]) > 0:
                idx = self._get_src_permutation_idx(indices)
                label_key = text_type + '_labels'  # 'obj_labels' or 'sub_labels'
                # idx: a tuple (batch_idx, src_idx)
                text_len = src_logits.shape[-1]
                target_classes_o = []
                for t, (_, J) in zip(targets, indices):
                    for j in J:
                        t_tensor = torch.zeros((text_len,))
                        t_tensor[t[label_key][j]] = 1
                        target_classes_o.append(t_tensor)
                        assert t_tensor.sum() == 1
                # Guard against no objects in all samples in this batch
                target_classes_o = torch.stack(target_classes_o, dim = 0).to(src_logits.device)
                # target_classes_o = torch.cat([t[label_key][J] for t, (_, J) in zip(targets, indices)])
                positive_map = torch.zeros(src_logits.shape, dtype = torch.bool).to(src_logits.device)
                # Replace the no_obj_token position of positive_map to be 1, if self.no_obj_embedding is used in ParSeDETR
                one_tensor = torch.ones((positive_map.shape[0], positive_map.shape[1]), device = positive_map.device)
                positive_map[:, :, positive_map.shape[2]-1] = one_tensor

                # target_classes: init with a tensor of size src_logits.shape[:2]
                #                 and filled with self.num_obj_classes (no object class)
                positive_map[idx] = target_classes_o.bool()
            else:
                print('This batch (all samples) has zero ' + text_type + 's.')
                for t in targets:
                    if 'image_id' in t.keys():
                        print(f"image_id: {t['image_id']}")
                positive_map = torch.zeros(src_logits.shape, dtype=torch.bool).to(src_logits.device)
        
        positive_logits = -src_logits.masked_fill(~positive_map, 0)
        negative_logits = src_logits

        if self.matching_symmetric:
            # calculation of vis-to-text loss
            vis_with_pos = positive_map.any(dim = 2)
            pos_term = positive_logits.sum(dim = 2)
            neg_term = negative_logits.logsumexp(dim = 2)

            num_positive = positive_map.sum(dim = 2) + 1e-6

            vis_to_text_loss = (pos_term / num_positive + neg_term).masked_fill(~vis_with_pos, 0).sum()
            
            # calculation of text-to-vis loss
            text_with_pos = positive_map.any(dim = 1)
            pos_term = positive_logits.sum(dim = 1)
            neg_term = negative_logits.logsumexp(dim = 1)

            num_positive = positive_map.sum(dim = 1) + 1e-6

            text_to_vis_loss = (pos_term / num_positive + neg_term).masked_fill(~text_with_pos, 0).sum()
            
            return (vis_to_text_loss + text_to_vis_loss) / 2
        else:
            # print('None-symmetric')
            # calculation of vis-to-text loss
            vis_with_pos = positive_map.any(dim = 2)
            pos_term = positive_logits.sum(dim = 2)
            neg_term = negative_logits.logsumexp(dim = 2)

            num_positive = positive_map.sum(dim = 2) + 1e-6

            vis_to_text_loss = (pos_term / num_positive + neg_term).masked_fill(~vis_with_pos, 0).sum()
            
            return vis_to_text_loss


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        
        # indices: list of tensor tuples
        # like [(tensor([ 5, 42, 51, 61]), tensor([2, 3, 0, 1])), (tensor([20]), tensor([0]))]
        batch_idx, src_idx = [], []
        for i, (src, _) in enumerate(indices):
            if src is not None:
                batch_idx.append(torch.full_like(src, i))
                src_idx.append(src)
        if batch_idx and src_idx:
            return torch.cat(batch_idx), torch.cat(src_idx)
        else:
            return None, None
    

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def loss_task_orth(self, outputs, targets, indices, num_interactions, **kwargs):
        if 'task_orth_loss' in outputs:
            return {'loss_task_orth': outputs['task_orth_loss']}
        return {'loss_task_orth': 0.0 * outputs['pred_verb_logits'].sum()}

    def loss_horizon_orth(self, outputs, targets, indices, num_interactions, **kwargs):
        if 'horizon_orth_loss' in outputs:
            return {'loss_horizon_orth': outputs['horizon_orth_loss']}
        return {'loss_horizon_orth': 0.0 * outputs['pred_verb_logits'].sum()}

    def get_loss(self, loss, outputs, targets, indices, num, **kwargs):
        loss_map = {
            'obj_labels': self.loss_obj_labels,
            'obj_cardinality': self.loss_obj_cardinality,
            'verb_labels': self.loss_verb_labels,
            'task_orth': self.loss_task_orth,
            'horizon_orth': self.loss_horizon_orth,
            # 'verb_labels': self.loss_gt_verb_recon,
            'sub_obj_boxes': self.loss_sub_obj_boxes,
            'entropy_bound':self.loss_entropy_bound,
            'kl_divergence':self.loss_kl_divergence,
            'verb_hm':self.loss_verb_hm,
            'semantic_similar':self.loss_semantic_similar,
            'verb_threshold':self.loss_verb_threshold,
            'masked_entity_modeling':self.loss_masked_entity_modeling,
            'verb_tagger':self.loss_verb_tagger,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num, **kwargs)

    def forward(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        if self.triplet_filtering:
            bs, num_query = outputs['pred_verb_logits'].shape[:2]
            cost_triplet = {bs_i:{} for bs_i in range(bs)}
            indices, cost_list = self.matcher(outputs_without_aux, targets, return_cost = True)
            C = 1 * cost_list[6] + 1 * cost_list[5] + 1 * cost_list[4] + \
                2.5 * cost_list[2] + 1 * cost_list[0]
            
            query_global = 0
            target_global = 0
            for bs_i, (I, J) in enumerate(indices):
                # target_cost = C[query_global + I, target_global + J] # scale giou to the range from 0 to 1
                for I_i, J_i in zip(I, J):
                    assert J_i not in cost_triplet[bs_i].keys()
                    cost_triplet[bs_i][int(J_i)] = C[query_global + I_i, target_global + J_i]
                query_global += num_query
                target_global += J.shape[0]
            
            # C = self.cost_obj_class * cost_obj_class + self.cost_obj_class * cost_sub_class + \
            #     self.cost_verb_class * cost_verb_class + \
            #     self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            # [cost_giou, (cost_sub_giou, cost_obj_giou), 
            #                  cost_bbox, (cost_sub_bbox, cost_obj_bbox), 
            #                  cost_verb_class, cost_sub_class, cost_obj_class]

            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices, indices_future, cost_list_i = self.matcher(aux_outputs, targets, return_cost = True)
                C_i = 1 * cost_list_i[6] + 1 * cost_list_i[5] + 1 * cost_list_i[4] + \
                      2.5 * cost_list_i[2] + 1 * cost_list_i[0]

                query_global = 0
                target_global = 0
                for bs_i, (I, J) in enumerate(indices):
                    # target_cost = C_i[query_global + I, target_global + J] # scale giou to the range from 0 to 1
                    for I_i, J_i in zip(I, J):
                        cost_triplet[bs_i][int(J_i)] += C_i[query_global + I_i, target_global + J_i]
                    query_global += num_query
                    target_global += J.shape[0]
            
            ## Perform outlier detection
            cost_triplet_list = []
            for c in cost_triplet.values():
                cost_triplet_list += list(c.values())
            if len(cost_triplet_list) > 0:
                cost_triplet_list = torch.stack(cost_triplet_list)
                up_thre = torch.mean(cost_triplet_list) + torch.std(cost_triplet_list) * 0.5
                
                flag_dict = {} # We keep it if it's True
                # gt_sum = 0
                # keep_sum = 0
                for bs_i, c in cost_triplet.items():
                    flag_i = torch.ones((len(c),), device = outputs['pred_verb_logits'].device).bool()
                    # gt_sum += len(c)
                    for j, c_j in c.items():
                        flag_i[j] = (c_j <= up_thre)
                    flag_dict[bs_i] = flag_i
                    # keep_sum += flag_i.float().sum()
                # print('Keeping ratio: {:.2f}'.format(keep_sum/gt_sum))

                for bs_i, t in enumerate(targets):
                    t['obj_labels'] = t['obj_labels'][flag_dict[bs_i]]
                    t['sub_labels'] = t['sub_labels'][flag_dict[bs_i]]
                    t['verb_labels'] = t['verb_labels'][flag_dict[bs_i]]
                    t['sub_boxes'] = t['sub_boxes'][flag_dict[bs_i]]
                    t['obj_boxes'] = t['obj_boxes'][flag_dict[bs_i]]
                # target['obj_labels'] = torch.zeros((0,), dtype=torch.int64)
                #     target['sub_labels'] = torch.zeros((0,), dtype=torch.int64)
                #     target['verb_labels'] = torch.zeros((0, len(rel_unique)), dtype=torch.float32)
                #     target['sub_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
                #     target['obj_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
                
            
            

        # Retrieve the matching between the outputs of the last layer and the targets
        if self.verb_tagger:
            indices = None
            #indices, indices_future = self.matcher(outputs_without_aux, targets)
            
        else:
            if "anticipation_verb_logits" in outputs_without_aux:
                indices, indices_future = self.matcher(outputs_without_aux, targets)
            else:
                indices = self.matcher(outputs_without_aux, targets)
                indices_future = None

        num_interactions = sum(len(t['obj_labels']) for t in targets)
        num_interactions = torch.as_tensor([num_interactions], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_interactions)
        num_interactions = torch.clamp(num_interactions / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:   # 'obj_labels', 'verb_labels', 'sub_obj_boxes', 'obj_cardinality'
            losses.update(self.get_loss(loss, outputs, targets, indices, num_interactions, indices_future=indices_future))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                if self.verb_tagger:
                    indices = None
                else:
                    if "anticipation_verb_logits" in aux_outputs:
                        indices, indices_future = self.matcher(aux_outputs, targets)
                    else:
                        indices = self.matcher(aux_outputs, targets)
                        indices_future = None
                
                for loss in self.losses:
                    if loss == 'verb_hm':
                        continue
                    kwargs = {'indices_future': indices_future}
                    if loss == 'obj_labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_interactions, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses


class PostProcessHOI(nn.Module):
    def __init__(self, subject_category_id, sigmoid = True, temperature = False, 
                        zero_shot_hoi_eval = False, verb_curing = False, num_frames=6):
        super().__init__()
        self.subject_category_id = subject_category_id
        self.sigmoid = sigmoid
        print('Post-processing with sigmoid? ', self.sigmoid)
        self.temperature = temperature
        if self.temperature:                  # soft object score: Softmax(logits / tao)
            self.tao = 0.07
        print('Post-processing with temperature? ', self.temperature)
        self.zero_shot_hoi_eval = zero_shot_hoi_eval
        print('Zero-shot eval on hoi dataset? ', self.zero_shot_hoi_eval)
        self.verb_curing = verb_curing        # weight verb score
        if self.verb_curing:   
            assert self.sigmoid is True
        print('Post-processing with verb_curing? ', self.verb_curing)

        self.num_frames = num_frames

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        out_obj_logits = outputs['pred_obj_logits']     # [bs, 100, 81]
        out_verb_logits = outputs['pred_verb_logits']   # [bs, 100, 117]
        out_sub_boxes = outputs['pred_sub_boxes']   # [bs, 100, 4] 
        out_obj_boxes = outputs['pred_obj_boxes']   # [bs, 100, 4] 
        anticipation_verb_logits = outputs.get('anticipation_verb_logits', None)

        if self.zero_shot_hoi_eval:
            assert 'pred_sub_logits' in outputs.keys()
            out_sub_logits = outputs['pred_sub_logits']
            if self.temperature:
                sub_prob = F.softmax(out_sub_logits/self.tao, -1)
            else:
                sub_prob = F.softmax(out_sub_logits, -1)
            sub_scores, sub_labels = sub_prob[..., :-1].max(-1)
            sub_mask = sub_labels == self.subject_category_id
            # sub_mask = sub_labels == 1 # For testing
            # out_obj_logits = out_obj_logits[sub_mask]
            # out_verb_logits = out_verb_logits[sub_mask]
            # out_sub_boxes = out_sub_boxes[sub_mask]
            # out_obj_boxes = out_obj_boxes[sub_mask]
            # print(sub_mask.shape, sub_mask.sum())
            # print(sub_labels[0])

        assert target_sizes.shape[1] == 2  # h, w
        assert len(out_obj_logits) == len(target_sizes)
        
        ## object scores
        if self.temperature:
            obj_prob = F.softmax(out_obj_logits/self.tao, -1)
        else:
            obj_prob = F.softmax(out_obj_logits, -1)
        obj_scores, obj_labels = obj_prob[..., :-1].max(-1)  
        # obj_prob[..., :-1] ([bs,100,80]) deletes the final class for no objects 
        # [bs, 100] [bs, 100] =  torch.max() returns values and indices
        
        ## boxes
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(obj_scores.device)
        sub_boxes = box_cxcywh_to_xyxy(out_sub_boxes)
        sub_boxes = sub_boxes * scale_fct[:, None, :]
        obj_boxes = box_cxcywh_to_xyxy(out_obj_boxes)
        obj_boxes = obj_boxes * scale_fct[:, None, :]  # scale 0~1. to 0~w and 0~h

        ## verb scores
        if self.sigmoid:
            if self.verb_curing:
                verb_scores = out_verb_logits.sigmoid() * outputs['curing_score']
            else:
                verb_scores = out_verb_logits.sigmoid()
        else:
            verb_scores = out_verb_logits
        
        ## anticipation verb scores
        if anticipation_verb_logits is not None:
            if self.sigmoid:
                anticipation_verb_scores = anticipation_verb_logits.sigmoid()
            else:
                anticipation_verb_scores = anticipation_verb_logits
        else:
            anticipation_verb_scores = [None] * len(obj_scores)
        
        results = []
        assert len(anticipation_verb_scores)==len(obj_scores), "Batch size mismatch between anticipation verb scores and object scores"
        for b_idx, (os, ol, vs, sb, ob, op, avs) in enumerate(zip(obj_scores, obj_labels, verb_scores, sub_boxes, obj_boxes, obj_prob[..., :-1], anticipation_verb_scores)):  # dispatch batch dimension
            if self.zero_shot_hoi_eval:
                s_flag = sub_mask[b_idx]
                os, ol, vs, sb, ob, op = \
                    os[s_flag], ol[s_flag], vs[s_flag], sb[s_flag], ob[s_flag], op[s_flag]
            
            sl = torch.full_like(ol, self.subject_category_id)    # sl(Subject label) denotes the person label, set subject_category_id by default
            
            '''l = torch.cat((sl, ol))  # l shape [200]
            b = torch.cat((sb, ob))  # b shape [200, 4]
            results.append({'labels': l.to('cpu'), 'boxes': b.to('cpu')})

            vs = vs * os.unsqueeze(1)    # multiply the object score, a general score for an classified object  [100, 117] * [100, 1] = [100, 117]
            if avs is not None:
                avs = avs * os.chunk(self.num_frames)[-1].repeat(4).unsqueeze(1)
            
            ids = torch.arange(b.shape[0])'''

            results.append({'verb_scores': vs, 'verb_scores_future': avs,
                                'sub_boxes': sb, 'obj_boxes': ob, 'sub_labels': sl, 'obj_labels': ol,
                                'obj_scores': os})
        return results


def build_anticipation_verb_weight_dict(args):
    total_coef = float(args.anticipation_verb_coef)
    gamma = float(args.anticipation_horizon_gamma)
    if total_coef < 0:
        raise ValueError("anticipation_verb_coef must be non-negative")
    if gamma < 0:
        raise ValueError("anticipation_horizon_gamma must be non-negative")

    horizons = [1, 3, 5, 7]
    raw_weights = [gamma ** i for i in range(len(horizons))]
    normalizer = sum(raw_weights)
    if normalizer <= 0:
        raw_weights = [1.0] + [0.0] * (len(horizons) - 1)
        normalizer = 1.0
    scaled_weights = [total_coef * weight / normalizer for weight in raw_weights]
    return {
        f'loss_verb_ce_f{horizon}': weight
        for horizon, weight in zip(horizons, scaled_weights)
    }


def build(args):
    model_file = args.model_file
    is_lstm = model_file in ('QPIC_LSTM', 'RLIP_ParSeDA_LSTM')
    is_rlip = model_file in ('RLIP_ParSeDA', 'RLIP_ParSeDA_LSTM')
    is_frame = args.sample_mode == 'frame'
    num_frames = 1 if is_frame else args.max_length
    anticipation = args.anticipation and not is_frame

    if 'swin' in args.backbone:
        backbone = build_swin_backbone(args)
    elif is_rlip:
        backbone = build_deformable_backbone(args)
    else:
        backbone = build_backbone(args)

    transformer = build_transformer(args)

    # Only the visual encoder of HOIDA uses the spatio-temporal position encoding in the backbone.
    if model_file != 'HOIDA' and not is_frame:
        backbone[1] = PositionEmbeddingSine(args.hidden_dim // 2, normalize=True)

    if model_file == 'HOIDA':
        model = HOIDA(
            backbone,
            transformer,
            num_frames=num_frames,
            num_obj_classes=args.num_obj_classes,
            num_verb_classes=args.num_verb_classes,
            num_queries=args.num_queries,
            aux_loss=args.aux_loss,
            anticipation=anticipation,
            args=args,
        )
    elif is_rlip:
        model = RLIP_ParSeDA(
            backbone,
            transformer,
            num_queries=args.num_queries,
            num_feature_levels=args.num_feature_levels,
            aux_loss=args.aux_loss and not is_lstm,
            with_box_refine=args.with_box_refine,
            args=args,
        )
        if is_lstm:
            model = RLIP_ParSeDA_LSTM(model, args.num_verb_classes, num_frames, anticipation=not is_frame)
    else:
        model = QPIC(
            backbone,
            transformer,
            num_obj_classes=args.num_obj_classes,
            num_verb_classes=args.num_verb_classes,
            num_queries=args.num_queries,
            aux_loss=args.aux_loss and not is_lstm,
            num_frames=1 if is_lstm else num_frames,
        )
        if is_lstm:
            model = QPIC_LSTM(
                model, args.num_verb_classes, num_frames,
                train_obj_clf=args.lstm_train_obj_clf,
                anticipation=not is_frame,
            )

    weight_dict = {'loss_verb_ce': args.verb_loss_coef}
    if is_lstm:
        losses = ['verb_labels']
        if not is_frame:
            weight_dict.update(build_anticipation_verb_weight_dict(args))
        if args.lstm_train_obj_clf:
            losses.append('obj_labels')
            weight_dict['loss_obj_ce'] = args.obj_loss_coef
    else:
        losses = ['obj_labels', 'verb_labels', 'sub_obj_boxes', 'obj_cardinality']
        weight_dict = {
            'loss_obj_ce': args.obj_loss_coef,
            'loss_verb_ce': args.verb_loss_coef,
            'loss_sub_bbox': args.bbox_loss_coef,
            'loss_obj_bbox': args.bbox_loss_coef,
            'loss_sub_giou': args.giou_loss_coef,
            'loss_obj_giou': args.giou_loss_coef,
        }
        if model_file == 'HOIDA' and not is_frame:
            weight_dict.update(build_anticipation_verb_weight_dict(args))
            if args.task_orth_coef > 0:
                losses.append('task_orth')
                weight_dict['loss_task_orth'] = args.task_orth_coef
            if args.horizon_orth_coef > 0:
                losses.append('horizon_orth')
                weight_dict['loss_horizon_orth'] = args.horizon_orth_coef

        if args.aux_loss:
            weight_dict.update({
                f'{key}_{layer}': weight
                for layer in range(args.dec_layers - 1)
                for key, weight in weight_dict.items()
            })

    criterion = SetCriterionHOI(
        num_obj_classes=args.num_obj_classes,
        num_queries=args.num_queries,
        num_verb_classes=args.num_verb_classes,
        matcher=build_matcher(args),
        weight_dict=weight_dict,
        eos_coef=args.eos_coef,
        losses=losses,
        verb_loss_type=args.verb_loss_type,
        obj_loss_type=args.obj_loss_type,
        giou_verb_label=args.giou_verb_label and not is_lstm,
        args=args,
    ).to(torch.device(args.device))
    postprocessors = {
        'hoi': PostProcessHOI(
            args.subject_category_id,
            sigmoid=args.verb_loss_type != 'focal_without_sigmoid',
            temperature='with_tem' in args.obj_loss_type,
        )
    }
    return model, criterion, postprocessors
