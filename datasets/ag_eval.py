# ------------------------------------------------------------------------
# Copyright (c) Hitachi, Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
import json
import os
import numpy as np
from collections import defaultdict


class AGEvaluator():
    def __init__(self, preds, gts, subject_category_id, args, duplicate=False, suffix=''):
        self.overlap_iou = 0.5
        self.max_hois = 100
        self.rare_limit = 25
        self.human_top_ks = [10, 20, 50, 100]
        self.human_score_threshold = 0.0
        self.output_dir = getattr(args, 'output_dir', '')
        self.suffix = suffix

        self.use_nms_filter = args.use_nms_filter
        print('Use NMS: ', self.use_nms_filter)
        self.thres_nms = args.thres_nms
        self.nms_alpha = args.nms_alpha
        self.nms_beta = args.nms_beta

        self.fp = defaultdict(list)
        self.tp = defaultdict(list)
        self.score = defaultdict(list)
        self.sum_gts = defaultdict(lambda: 0)
        
        self.preds = []
        for img_preds in preds:
            img_preds = {k: v.to('cpu').numpy() for k, v in img_preds.items()}
            bboxes = [{'bbox': bbox, 'category_id': label} for bbox, label in zip(img_preds['boxes'], img_preds['labels'])]
            '''if duplicate:
                hoi_scores = np.split(img_preds['verb_scores'], args.max_length, axis=0)   #shape: (pair, num_verbs)
                subject_ids = np.split(np.tile(img_preds['sub_ids'], (args.num_verb_classes, 1)).T, args.max_length, axis=0)
                object_ids = np.split(np.tile(img_preds['obj_ids'], (args.num_verb_classes, 1)).T, args.max_length, axis=0)
                verb_labels = np.tile(np.arange(args.num_verb_classes), hoi_scores[0].shape[0])  #all verb labels for each pair(extend to pair*num_verbs)

                for hoi_score_frame, sub_id_frame, object_ids_frame in zip(hoi_scores, subject_ids, object_ids):
                    hoi_score_frame = hoi_score_frame.ravel()
                    subject_ids_frame = sub_id_frame.ravel()
                    object_ids_frame = object_ids_frame.ravel()

                    assert len(subject_ids_frame) > 0, "No hoi pairs detected in the frame."  
                    hois = [{'subject_id': subject_id, 'object_id': object_id, 'category_id': category_id, 'score': score} for
                            subject_id, object_id, category_id, score in zip(subject_ids_frame, object_ids_frame, verb_labels, hoi_score_frame)]
                    hois.sort(key=lambda k: (k.get('score', 0)), reverse=True)
                    hois = hois[:self.max_hois]

                    self.preds.append({
                        'predictions': bboxes,
                        'hoi_prediction': hois
                    })
            else:'''
            hoi_scores = img_preds['verb_scores'] * img_preds['obj_scores'][:, None]
            if len(hoi_scores) == 0:     # no hoi pairs detected
                self.preds.append({
                    'predictions': bboxes,
                    'hoi_prediction': []
                })
                continue

            verb_labels = np.tile(np.arange(hoi_scores.shape[1]), (hoi_scores.shape[0], 1))  #all verb labels for each pair(extend to pair*num_verbs)
            subject_ids = np.tile(img_preds['sub_ids'], (hoi_scores.shape[1], 1)).T
            object_ids = np.tile(img_preds['obj_ids'], (hoi_scores.shape[1], 1)).T

            hoi_scores = hoi_scores.ravel()
            verb_labels = verb_labels.ravel()
            subject_ids = subject_ids.ravel()
            object_ids = object_ids.ravel()
            
            hois = [{'subject_id': subject_id, 'object_id': object_id, 'category_id': verb_id, 'score': score} 
                    for subject_id, object_id, verb_id, score in zip(subject_ids, object_ids, verb_labels, hoi_scores)]
            hois.sort(key=lambda k: (k.get('score', 0)), reverse=True)
            hois = hois[:self.max_hois]       # keep top max_hois

            if self.use_nms_filter:
                pred_triplets={}
                keep_indices = []
                for i, hoi in enumerate(hois):
                    triplet = (bboxes[hoi['subject_id']]['category_id'], bboxes[hoi['object_id']]['category_id'], hoi['category_id'])
                    if triplet not in pred_triplets:
                        pred_triplets[triplet] = {'subs':[], 'objs':[], 'scores':[], 'indexes':[]}
                    pred_triplets[triplet]['subs'].append(bboxes[hoi['subject_id']]['bbox'])
                    pred_triplets[triplet]['objs'].append(bboxes[hoi['object_id']]['bbox'])
                    pred_triplets[triplet]['scores'].append(hoi['score'])
                    pred_triplets[triplet]['indexes'].append(i)
                
                for triplet, values in pred_triplets.items():
                    indices = self.pairwise_nms(np.array(values['subs']), np.array(values['objs']), np.array(values['scores']))
                    indices = list(np.array(values['indexes'])[indices])
                    keep_indices.extend(indices)
                #print(f"{len(keep_indices)} pairs kept after NMS")
                hois = [hois[i] for i in keep_indices]  # keep NMS indices
            
            self.preds.append({
                'predictions': bboxes,
                'hoi_prediction': hois
            })

        self.gt_triplets = []
        self.gts = []
        for img_gts in gts:
            '''if duplicate:
                win_gts = {k: v.to('cpu').numpy() for k,v in img_gts.items() if k in ['boxes', 'labels', 'hois']}
                win_gts = [dict(zip(win_gts.keys(), values)) for values in zip(*win_gts.values())]
                for img_gts in win_gts:
                    self.gts.append({
                        'annotations': [{'bbox': bbox, 'category_id': label} for bbox, label in zip(img_gts['boxes'], img_gts['labels'])],
                        'hoi_annotation': [{'subject_id': hoi[0], 'object_id': hoi[1], 'category_id': hoi[2]} for hoi in img_gts['hois']]
                    })
                    for hoi in self.gts[-1]['hoi_annotation']:
                        triplet = (self.gts[-1]['annotations'][hoi['subject_id']]['category_id'],
                                self.gts[-1]['annotations'][hoi['object_id']]['category_id'],
                                hoi['category_id'])

                        if triplet not in self.gt_triplets:
                            self.gt_triplets.append(triplet)

                        self.sum_gts[triplet] += 1
            else:'''
            img_gts = {k: v.numpy() if k not in ['id', 'size', 'orig_size', 'file_names', 'hois'] else v for k, v in img_gts.items()}
            hoi_annotation = self.normalize_hoi_annotation(img_gts.get('hois', []))
            labels = img_gts['labels']
            annotations = [{'bbox': bbox, 'category_id': int(label)} for bbox, label in zip(img_gts['boxes'], labels)]
            self.gts.append({
                'annotations': annotations,
                'hoi_annotation': hoi_annotation
            })

            for hoi in self.gts[-1]['hoi_annotation']:
                sub_id = int(hoi['subject_id'])
                obj_id = int(hoi['object_id'])
                if sub_id < 0 or obj_id < 0 or sub_id >= len(labels) or obj_id >= len(labels):
                    continue
                triplet = (int(labels[sub_id]),
                        int(labels[obj_id]),
                        int(hoi['category_id']))

                if triplet not in self.gt_triplets:
                    self.gt_triplets.append(triplet)

                self.sum_gts[triplet] += 1
        
        self.set_rare_hois(self.rare_limit)

    def normalize_hoi_annotation(self, hois):
        # Convert frame-mode tensor/list triples and clip-mode dicts into one dict format.
        if hois is None:
            return []
        if isinstance(hois, dict):
            hois = [hois]
        if hasattr(hois, 'tolist'):
            hois = hois.tolist()
        if isinstance(hois, tuple):
            hois = list(hois)
        if len(hois) == 0:
            return []
        if isinstance(hois[0], (int, float, np.integer, np.floating)):
            hois = [hois]
        normalized = []
        for hoi in hois:
            if hasattr(hoi, 'tolist'):
                hoi = hoi.tolist()
            if isinstance(hoi, dict):
                normalized.append({
                    'subject_id': int(hoi['subject_id']),
                    'object_id': int(hoi['object_id']),
                    'category_id': int(hoi['category_id']),
                })
            elif isinstance(hoi, (list, tuple)) and len(hoi) >= 3:
                normalized.append({
                    'subject_id': int(hoi[0]),
                    'object_id': int(hoi[1]),
                    'category_id': int(hoi[2]),
                })
            else:
                continue
        return normalized
    

    def set_rare_hois(self, rare_limit):
        self.rare_triplets = []
        self.non_rare_triplets = []
        for triplet in self.gt_triplets:
            num = self.sum_gts[triplet]
            if num < rare_limit:
                self.rare_triplets.append(triplet)
            else:
                self.non_rare_triplets.append(triplet)
    
    def pairwise_nms(self, subs, objs, scores):
        '''
        sx1, sy1, sx2, sy2 = subs[:, 0], subs[:, 1], subs[:, 2], subs[:, 3]
        ox1, oy1, ox2, oy2 = objs[:, 0], objs[:, 1], objs[:, 2], objs[:, 3]

        sub_areas = (sx2 - sx1 + 1) * (sy2 - sy1 + 1)
        obj_areas = (ox2 - ox1 + 1) * (oy2 - oy1 + 1)

        order = scores.argsort()[::-1]

        keep_inds = []
        while order.size > 0:
            i = order[0]
            keep_inds.append(i)

            sxx1 = np.maximum(sx1[i], sx1[order[1:]])
            syy1 = np.maximum(sy1[i], sy1[order[1:]])
            sxx2 = np.minimum(sx2[i], sx2[order[1:]])
            syy2 = np.minimum(sy2[i], sy2[order[1:]])

            sw = np.maximum(0.0, sxx2 - sxx1 + 1)
            sh = np.maximum(0.0, syy2 - syy1 + 1)
            sub_inter = sw * sh
            sub_union = sub_areas[i] + sub_areas[order[1:]] - sub_inter

            oxx1 = np.maximum(ox1[i], ox1[order[1:]])
            oyy1 = np.maximum(oy1[i], oy1[order[1:]])
            oxx2 = np.minimum(ox2[i], ox2[order[1:]])
            oyy2 = np.minimum(oy2[i], oy2[order[1:]])

            ow = np.maximum(0.0, oxx2 - oxx1 + 1)
            oh = np.maximum(0.0, oyy2 - oyy1 + 1)
            obj_inter = ow * oh
            obj_union = obj_areas[i] + obj_areas[order[1:]] - obj_inter

            ovr = np.power(sub_inter/sub_union, self.nms_alpha) * np.power(obj_inter / obj_union, self.nms_beta)
            inds = np.where(ovr <= self.thres_nms)[0]   # return (inds)

            order = order[inds + 1]
        '''
        order = scores.argsort()[::-1]
        keep_inds = []
        while order.size > 0:
            i = order[0]
            keep_inds.append(i)
            sub_iou=self.compute_IOU(subs[i], subs[order[1:]])
            obj_iou=self.compute_IOU(objs[i], objs[order[1:]])
            ovr = np.power(sub_iou, self.nms_alpha) * np.power(obj_iou, self.nms_beta)
            inds = np.where(ovr <= self.thres_nms)[0]
            order = order[inds + 1]
        return keep_inds


    def evaluate(self):
        for img_preds, img_gts in zip(self.preds, self.gts):
            pred_bboxes = img_preds['predictions']
            gt_bboxes = img_gts['annotations']
            pred_hois = img_preds['hoi_prediction']
            gt_hois = img_gts['hoi_annotation']
            if len(gt_bboxes) > 0:
                bbox_pairs, bbox_overlaps = self.compute_iou_mat(gt_bboxes, pred_bboxes)
                self.compute_fptp(pred_hois, gt_hois, bbox_pairs, pred_bboxes, bbox_overlaps)
            else:
                for pred_hoi in pred_hois:
                    triplet = [pred_bboxes[pred_hoi['subject_id']]['category_id'],
                               pred_bboxes[pred_hoi['object_id']]['category_id'], pred_hoi['category_id']]
                    if triplet not in self.gt_triplets:
                        continue
                    self.tp[triplet].append(0)
                    self.fp[triplet].append(1)
                    self.score[triplet].append(pred_hoi['score'])
        map = self.compute_map()
        human_centric_recall = self.compute_human_centric_recall_k()
        map.update(human_centric_recall)
        return map

    def compute_map(self, save_all_APs=True):
        ap = defaultdict(lambda: 0)
        rare_ap = defaultdict(lambda: 0)
        non_rare_ap = defaultdict(lambda: 0)
        max_recall = defaultdict(lambda: 0)
        for triplet in self.gt_triplets:
            sum_gts = self.sum_gts[triplet]
            if sum_gts == 0:
                continue

            tp = np.array((self.tp[triplet]))
            fp = np.array((self.fp[triplet]))
            if len(tp) == 0:
                ap[triplet] = 0
                max_recall[triplet] = 0
                if triplet in self.rare_triplets:
                    rare_ap[triplet] = 0
                elif triplet in self.non_rare_triplets:
                    non_rare_ap[triplet] = 0
                else:
                    print('Warning: triplet {} is neither in rare triplets nor in non-rare triplets'.format(triplet))
                continue

            score = np.array(self.score[triplet])
            sort_inds = np.argsort(-score)
            fp = fp[sort_inds]
            tp = tp[sort_inds]
            fp = np.cumsum(fp)
            tp = np.cumsum(tp)
            rec = tp / sum_gts
            prec = tp / (fp + tp)
            ap[triplet] = self.voc_ap(rec, prec)
            max_recall[triplet] = np.amax(rec)
            if triplet in self.rare_triplets:
                rare_ap[triplet] = ap[triplet]
            elif triplet in self.non_rare_triplets:
                non_rare_ap[triplet] = ap[triplet]
            else:
                print('Warning: triplet {} is neither in rare triplets nor in non-rare triplets'.format(triplet))
        if save_all_APs:
            ap=dict(sorted(ap.items(), key=lambda k: k[1]))
            rare_ap=dict(sorted(rare_ap.items(), key=lambda k: k[1]))
            non_rare_ap=dict(sorted(non_rare_ap.items(), key=lambda k: k[1])) 
            output_dir = self.output_dir or '.'
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, f'ap_list{self.suffix}.json'), 'w') as f:
                json.dump({str(k): float(v) for k, v in ap.items()}, f, indent=4, ensure_ascii=False)
            with open(os.path.join(output_dir, f'rare_ap_list{self.suffix}.json'), 'w') as f:
                json.dump({str(k): float(v) for k, v in rare_ap.items()}, f, indent=4, ensure_ascii=False)
            with open(os.path.join(output_dir, f'non_rare_ap_list{self.suffix}.json'), 'w') as f:
                json.dump({str(k): float(v) for k, v in non_rare_ap.items()}, f, indent=4, ensure_ascii=False)
        def mean_or_zero(values):
            values = list(values)
            return float(np.mean(values)) if values else 0.0

        m_ap = mean_or_zero(ap.values())
        m_ap_rare = mean_or_zero(rare_ap.values())
        m_ap_non_rare = mean_or_zero(non_rare_ap.values())
        m_max_recall = mean_or_zero(max_recall.values())

        print('--------------------')
        print('mAP: {} mAP rare: {}  mAP non-rare: {}  mean max recall: {}'.format(m_ap, m_ap_rare, m_ap_non_rare, m_max_recall))
        print('--------------------')

        return {'mAP': m_ap, 'mAP_rare': m_ap_rare, 'mAP_non_rare': m_ap_non_rare, 'mean_max_recall': m_max_recall}

    def voc_ap(self, rec, prec, use_07_metric=True):
        if use_07_metric:              # VOC 2007 11-point
            ap = 0.
            for t in np.arange(0., 1.1, 0.1):
                if np.sum(rec >= t) == 0:
                    p = 0
                else:
                    p = np.max(prec[rec >= t])
                ap = ap + p / 11.
        else:                         # VOC 2012 P-R curve method
            # first append sentinel values at the end
            mrec = np.concatenate(([0.0], rec, [1.0]))
            mpre = np.concatenate(([0.0], prec, [0.0]))

            # compute the precision envelope
            for i in range(mpre.size - 1, 0, -1):
                mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

            # to calculate area under PR curve, look for points
            # where X axis (recall) changes value
            i = np.where(mrec[1:] != mrec[:-1])[0]

            # and sum (\Delta recall) * prec
            ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

        return ap

    def compute_human_centric_recall_k(self):
        """
        Compute recall@k and recall_h@k in a human-centric way.

        Data structures used in this function:
        - self.preds: list[dict], one item per frame/clip. Each dict has:
          - 'predictions': list[dict], each box dict = {'bbox': [x1, y1, x2, y2], 'category_id': int}
          - 'hoi_prediction': list[dict], each hoi dict =
            {'subject_id': int, 'object_id': int, 'category_id': int, 'score': float}
        - self.gts: list[dict], aligned with self.preds. Each dict has:
          - 'annotations': list[dict], same box dict format as predictions
          - 'hoi_annotation': list[dict], same hoi format without score

        Metrics produced:
        - recall@k: frame-level recall over all GT interactions in a frame/clip.
        - recall_h@k: human-level recall, computed separately for each GT human.

        Matching rule:
        - A predicted pair matches a GT pair when subject and object boxes both match
          GT boxes with IoU >= self.overlap_iou and category ids are consistent
          (enforced by compute_iou_mat category-aware matching).
        """
        # Collect per-sample recalls first, then average at the end.
        recall_frame_top_all = [[] for _ in self.human_top_ks]
        recall_human_top_all = [[] for _ in self.human_top_ks]
        num_gt_human = 0
        num_pred_human = 0
        gt_triplet_set = set(self.gt_triplets)

        for img_preds, img_gts in zip(self.preds, self.gts):
            # Predicted boxes/hois for current sample.
            pred_bboxes = img_preds['predictions']
            pred_hois = img_preds['hoi_prediction']
            # GT HOI annotations for current sample.
            gt_hois = img_gts['hoi_annotation']

            # No GT HOI -> this sample does not contribute to recall metrics.
            if len(gt_hois) == 0:
                continue

            # Keep only HOI instances whose (sub_cls, obj_cls, verb) triplet exists in GT triplets.
            # This aligns recall sorting with mAP logic and prevents non-evaluable triplets
            # from occupying top-k score slots.
            filtered_pred_hois = []
            for hoi in pred_hois:
                subj_idx = int(hoi['subject_id'])
                obj_idx = int(hoi['object_id'])
                if subj_idx < 0 or obj_idx < 0:
                    continue
                if subj_idx >= len(pred_bboxes) or obj_idx >= len(pred_bboxes):
                    continue
                triplet = (
                    pred_bboxes[subj_idx]['category_id'],
                    pred_bboxes[obj_idx]['category_id'],
                    int(hoi['category_id']),
                )
                if triplet in gt_triplet_set:
                    filtered_pred_hois.append(hoi)
            pred_hois = filtered_pred_hois

            # Build a dense verb axis [0..num_verbs-1] large enough for both GT and predictions.
            num_verbs = 1 + max(
                [hoi['category_id'] for hoi in gt_hois] +
                [hoi['category_id'] for hoi in pred_hois]
            ) if (len(gt_hois) > 0 or len(pred_hois) > 0) else 0
            if num_verbs == 0:
                continue

            # GT pair list and its multi-hot interaction matrix:
            # pair_idxes_gt: [N_gt_pair, 2], interaction_distribution_gt: [N_gt_pair, V]
            pair_idxes_gt, interaction_distribution_gt = self.build_gt_pair_interactions(
                gt_hois,
                num_verbs,
            )
            if len(pair_idxes_gt) == 0:
                continue

            # Build unique predicted (subject_id, object_id) pair list from hoi_prediction.
            pair_to_idx_pred = {}
            pair_idxes = []
            for hoi in pred_hois:
                subj_idx = int(hoi['subject_id'])
                obj_idx = int(hoi['object_id'])
                # Skip invalid indices.
                if subj_idx < 0 or obj_idx < 0:
                    continue
                if subj_idx >= len(pred_bboxes) or obj_idx >= len(pred_bboxes):
                    continue
                pair = (subj_idx, obj_idx)
                if pair not in pair_to_idx_pred:
                    pair_to_idx_pred[pair] = len(pair_idxes)
                    pair_idxes.append([subj_idx, obj_idx])

            # Convert hoi list into pair-by-verb score matrix:
            # triplet_scores shape [N_pred_pair, V], keep max score per (pair, verb).
            triplet_scores = np.zeros((len(pair_idxes), num_verbs), dtype=np.float32)
            for hoi in pred_hois:
                subj_idx = int(hoi['subject_id'])
                obj_idx = int(hoi['object_id'])
                verb_idx = int(hoi['category_id'])
                score = float(hoi.get('score', 0.0))
                pair = (subj_idx, obj_idx)
                idx_pair = pair_to_idx_pred.get(pair, None)
                if idx_pair is None:
                    continue
                if verb_idx < 0 or verb_idx >= num_verbs:
                    continue
                if score > triplet_scores[idx_pair, verb_idx]:
                    triplet_scores[idx_pair, verb_idx] = score

            pair_idxes = np.asarray(pair_idxes, dtype=np.int64)
            pair_idxes_gt = np.asarray(pair_idxes_gt, dtype=np.int64)
            interaction_distribution_gt = np.asarray(interaction_distribution_gt, dtype=np.float32)

            # Total number of positive GT interactions in this sample (frame-level denominator).
            gt_count_frame = float(np.sum(interaction_distribution_gt))
            if gt_count_frame <= 0:
                continue

            gt_human_idxes = sorted({int(pair_idx_gt[0]) for pair_idx_gt in pair_idxes_gt})
            num_gt_human += len(gt_human_idxes)

            # If no predicted pair exists, frame-level and human-level recall are all zero.
            if len(pair_idxes) == 0:
                for idx_k in range(len(self.human_top_ks)):
                    recall_frame_top_all[idx_k].append(0.0)
                    for _ in gt_human_idxes:
                        recall_human_top_all[idx_k].append(0.0)
                continue

            # Match predicted boxes to GT boxes using category-aware IoU matrix.
            gt_bboxes = img_gts['annotations']
            bbox_pred_gt_map, bbox_pred_gt_overlap = self.compute_iou_mat(gt_bboxes, pred_bboxes)

            # pred_to_gt_overlap_map[pred_box_idx][gt_box_idx] = iou
            pred_to_gt_overlap_map = {}
            for pred_idx, gt_idxes in bbox_pred_gt_map.items():
                pred_to_gt_overlap_map[pred_idx] = {
                    gt_idx: overlap
                    for gt_idx, overlap in zip(gt_idxes, bbox_pred_gt_overlap[pred_idx])
                }

            # interaction_gts has same shape as triplet_scores and stores matched GT labels.
            # pair_to_gt_pair stores one-to-one pair matching index, -1 means unmatched.
            interaction_gts = np.zeros_like(triplet_scores, dtype=np.float32)
            pair_to_gt_pair = np.full(len(pair_idxes), -1, dtype=np.int64)
            matched_gt_pair = set()

            # Greedy pair matching: each GT pair can be claimed by at most one predicted pair.
            for idx_pair, pair_idx_pred in enumerate(pair_idxes):
                subj_idx_pred = int(pair_idx_pred[0])
                obj_idx_pred = int(pair_idx_pred[1])
                if subj_idx_pred not in pred_to_gt_overlap_map or obj_idx_pred not in pred_to_gt_overlap_map:
                    continue

                subj_matches = pred_to_gt_overlap_map[subj_idx_pred]
                obj_matches = pred_to_gt_overlap_map[obj_idx_pred]
                max_idx_pair_gt = -1
                max_iou = 0.0
                for idx_pair_gt, pair_idx_gt in enumerate(pair_idxes_gt):
                    subj_idx_gt = int(pair_idx_gt[0])
                    obj_idx_gt = int(pair_idx_gt[1])
                    subj_iou = subj_matches.get(subj_idx_gt, -1.0)
                    obj_iou = obj_matches.get(obj_idx_gt, -1.0)
                    if subj_iou < 0 or obj_iou < 0:
                        continue
                    min_iou_pair = min(subj_iou, obj_iou)
                    if min_iou_pair > max_iou:
                        max_iou = min_iou_pair
                        max_idx_pair_gt = idx_pair_gt

                if max_idx_pair_gt >= 0 and max_idx_pair_gt not in matched_gt_pair:
                    matched_gt_pair.add(max_idx_pair_gt)
                    pair_to_gt_pair[idx_pair] = max_idx_pair_gt
                    interaction_gts[idx_pair] = interaction_distribution_gt[max_idx_pair_gt]

            # Frame-level recall@k: flatten all (pair, verb) scores and count top-k true positives.
            sorted_idx_frame = np.argsort(-triplet_scores.reshape(-1))
            sorted_gts_frame = interaction_gts.reshape(-1)[sorted_idx_frame]
            for idx_k, kk in enumerate(self.human_top_ks):
                true_positive_topk = float(np.sum(sorted_gts_frame[:kk]))
                recall_frame_top_all[idx_k].append(true_positive_topk / gt_count_frame)

            # Map predicted human boxes to GT human boxes (best IoU match among GT humans).
            gt_human_set = set(gt_human_idxes)
            pred_human_to_gt_human = {}
            for pred_human_idx in np.unique(pair_idxes[:, 0]):
                pred_human_idx = int(pred_human_idx)
                if pred_human_idx not in pred_to_gt_overlap_map:
                    continue
                max_gt_human_idx = -1
                max_human_iou = 0.0
                for gt_idx, iou in pred_to_gt_overlap_map[pred_human_idx].items():
                    if gt_idx in gt_human_set and iou > max_human_iou:
                        max_human_iou = iou
                        max_gt_human_idx = gt_idx
                if max_gt_human_idx >= 0:
                    pred_human_to_gt_human[pred_human_idx] = max_gt_human_idx
            num_pred_human += len(pred_human_to_gt_human)

            # Group predicted pair indices by matched GT human id.
            gt_human_to_pair_idxes_pred = {human_idx: [] for human_idx in gt_human_idxes}
            for idx_pair, pair_idx_pred in enumerate(pair_idxes):
                pred_human_idx = int(pair_idx_pred[0])
                matched_gt_human_idx = pred_human_to_gt_human.get(pred_human_idx, None)
                if matched_gt_human_idx is not None:
                    gt_human_to_pair_idxes_pred[matched_gt_human_idx].append(idx_pair)

            # Human-level recall_h@k: compute recall independently for each GT human.
            for gt_human_idx in gt_human_idxes:
                gt_pair_mask = pair_idxes_gt[:, 0] == gt_human_idx
                gt_count_human = float(np.sum(interaction_distribution_gt[gt_pair_mask]))
                if gt_count_human <= 0:
                    continue

                pred_pair_idxes_human = gt_human_to_pair_idxes_pred.get(gt_human_idx, [])
                if len(pred_pair_idxes_human) == 0:
                    for idx_k in range(len(self.human_top_ks)):
                        recall_human_top_all[idx_k].append(0.0)
                    continue

                pred_pair_idxes_human = np.asarray(pred_pair_idxes_human, dtype=np.int64)
                triplet_scores_human = triplet_scores[pred_pair_idxes_human].reshape(-1)
                interaction_gts_human = np.zeros((len(pred_pair_idxes_human), num_verbs), dtype=np.float32)
                for idx_local, idx_pair_pred in enumerate(pred_pair_idxes_human):
                    idx_pair_gt = pair_to_gt_pair[idx_pair_pred]
                    if idx_pair_gt >= 0 and int(pair_idxes_gt[idx_pair_gt][0]) == gt_human_idx:
                        interaction_gts_human[idx_local] = interaction_distribution_gt[idx_pair_gt]

                sorted_idx_human = np.argsort(-triplet_scores_human)
                sorted_gts_human = interaction_gts_human.reshape(-1)[sorted_idx_human]
                for idx_k, kk in enumerate(self.human_top_ks):
                    true_positive_topk = float(np.sum(sorted_gts_human[:kk]))
                    recall_human_top_all[idx_k].append(true_positive_topk / gt_count_human)

        # Aggregate by mean over samples/humans.
        metrics = {}
        for idx_k, kk in enumerate(self.human_top_ks):
            values_frame = np.array(recall_frame_top_all[idx_k], dtype=np.float64)
            values_human = np.array(recall_human_top_all[idx_k], dtype=np.float64)
            metrics[f'recall@{kk}'] = float(np.nanmean(values_frame)) if values_frame.size > 0 else float('nan')
            metrics[f'recall_h@{kk}'] = float(np.nanmean(values_human)) if values_human.size > 0 else float('nan')
        return metrics

    def build_gt_pair_interactions(self, gt_hois, num_verbs):
        pair_to_idx = {}
        pair_idxes_gt = []
        interaction_distribution_gt = []
        for gt_hoi in gt_hois:
            pair = (gt_hoi['subject_id'], gt_hoi['object_id'])
            if pair not in pair_to_idx:
                pair_to_idx[pair] = len(pair_idxes_gt)
                pair_idxes_gt.append([gt_hoi['subject_id'], gt_hoi['object_id']])
                interaction_distribution_gt.append([0.0] * num_verbs)
            interaction_distribution_gt[pair_to_idx[pair]][gt_hoi['category_id']] = 1.0
        return pair_idxes_gt, interaction_distribution_gt

    def multi_label_recall(self, gts, preds, gt_counts=None):
        if gt_counts is None:
            gt_counts = []
        recalls = []
        for idx, (gt, pred) in enumerate(zip(gts, preds)):
            if len(gt_counts) > 0:
                gt_count = gt_counts[idx]
            else:
                gt_count = np.sum(gt)
            gt = np.asarray(gt).astype(bool)
            pred = np.asarray(pred).astype(bool)
            intersection = gt * pred
            if gt_count > 0:
                recalls.append(np.sum(intersection) / gt_count)
        if len(recalls) == 0:
            return np.nan
        return np.mean(recalls)

    def compute_fptp(self, pred_hois, gt_hois, match_pairs, pred_bboxes, bbox_overlaps):
        pos_pred_ids = match_pairs.keys()
        vis_tag = np.zeros(len(gt_hois))
        pred_hois.sort(key=lambda k: (k.get('score', 0)), reverse=True)
        if len(pred_hois) != 0:
            for pred_hoi in pred_hois:
                is_match = 0
                if len(match_pairs) != 0 and pred_hoi['subject_id'] in pos_pred_ids and pred_hoi['object_id'] in pos_pred_ids:
                    pred_sub_ids = match_pairs[pred_hoi['subject_id']]
                    pred_obj_ids = match_pairs[pred_hoi['object_id']]
                    pred_sub_overlaps = bbox_overlaps[pred_hoi['subject_id']]
                    pred_obj_overlaps = bbox_overlaps[pred_hoi['object_id']]
                    pred_category_id = pred_hoi['category_id']
                    max_overlap = 0
                    max_gt_hoi = 0
                    for gt_hoi in gt_hois:
                        if gt_hoi['subject_id'] in pred_sub_ids and gt_hoi['object_id'] in pred_obj_ids \
                           and pred_category_id == gt_hoi['category_id']:
                            is_match = 1
                            min_overlap_gt = min(pred_sub_overlaps[pred_sub_ids.index(gt_hoi['subject_id'])],
                                                 pred_obj_overlaps[pred_obj_ids.index(gt_hoi['object_id'])])
                            if min_overlap_gt > max_overlap:
                                max_overlap = min_overlap_gt
                                max_gt_hoi = gt_hoi
                triplet = (pred_bboxes[pred_hoi['subject_id']]['category_id'], pred_bboxes[pred_hoi['object_id']]['category_id'],
                           pred_hoi['category_id'])
                if triplet not in self.gt_triplets:
                    continue
                if is_match == 1 and vis_tag[gt_hois.index(max_gt_hoi)] == 0:
                    self.fp[triplet].append(0)
                    self.tp[triplet].append(1)
                    vis_tag[gt_hois.index(max_gt_hoi)] =1
                else:
                    self.fp[triplet].append(1)
                    self.tp[triplet].append(0)
                self.score[triplet].append(pred_hoi['score'])

    def compute_iou_mat(self, bbox_list1, bbox_list2):
        ''' Compute the IoU matrix between two list of bboxes
        Args:
            bbox_list1, bbox_list2: list of bboxes, each bbox is a dict with keys: 'bbox' and 'category_id'
        Returns:
            match_pairs_dict: key is the pred index , value is gt index
            match_pair_overlaps: key is the pred index , value is IoU with matched gt boxes
        '''
        iou_mat = np.zeros((len(bbox_list1), len(bbox_list2)))
        if len(bbox_list1) == 0 or len(bbox_list2) == 0:
            return {}, {}
        for i, bbox1 in enumerate(bbox_list1):
            for j, bbox2 in enumerate(bbox_list2):
                if bbox1['category_id'] == bbox2['category_id']:
                    iou_i = self.compute_IOU(bbox1['bbox'], bbox2['bbox'])
                else:
                    iou_i = 0
                iou_mat[i, j] = iou_i
        
        # create a binary mask for the IoU matrix
        iou_mat_ov=iou_mat.copy()
        iou_mat[iou_mat>=self.overlap_iou] = 1
        iou_mat[iou_mat<self.overlap_iou] = 0

        match_pairs = np.nonzero(iou_mat)  #np.nonzero returns the indices of on-zero elements 
        match_pairs_dict = {}
        match_pair_overlaps = {}
        if iou_mat.max() > 0:
            for i, pred_id in enumerate(match_pairs[1]): #match_pairs[0]:gt indices, match_pairs[1]: pred indices
                if pred_id not in match_pairs_dict.keys():
                    match_pairs_dict[pred_id] = []
                    match_pair_overlaps[pred_id]=[]
                match_pairs_dict[pred_id].append(match_pairs[0][i])
                match_pair_overlaps[pred_id].append(iou_mat_ov[match_pairs[0][i],pred_id])
        return match_pairs_dict, match_pair_overlaps

    def compute_IOU(self, bbox1, bbox2):
        '''
        if isinstance(bbox1['category_id'], str):
            bbox1['category_id'] = int(bbox1['category_id'].replace('\n', ''))
        if isinstance(bbox2['category_id'], str):
            bbox2['category_id'] = int(bbox2['category_id'].replace('\n', ''))
        if bbox1['category_id'] == bbox2['category_id']:
        '''
        rec1 = bbox1
        rec2 = bbox2
        # computing area of each rectangles
        S_rec1 = (rec1[...,2] - rec1[...,0]+1) * (rec1[...,3] - rec1[...,1]+1)
        S_rec2 = (rec2[...,2] - rec2[...,0]+1) * (rec2[...,3] - rec2[...,1]+1)

        # computing the sum_area
        sum_area = S_rec1 + S_rec2

        # find the each edge of intersect rectangle
        left_line = np.maximum(rec1[...,1], rec2[...,1])
        right_line = np.minimum(rec1[...,3], rec2[...,3])
        top_line = np.maximum(rec1[...,0], rec2[...,0])
        bottom_line = np.minimum(rec1[...,2], rec2[...,2])
        
        # judge if there is an intersect
        #if left_line >= right_line or top_line >= bottom_line:
        #    return 0
        #else:
        #    intersect = (right_line - left_line+1) * (bottom_line - top_line+1)
        width = np.maximum(0.0, right_line - left_line + 1)
        height = np.maximum(0.0, bottom_line - top_line + 1)
        intersect = width * height

        return intersect / (sum_area - intersect)
        '''
        else:
            return 0
        '''


def triplet_nms_filter(preds, num_alpha, num_beta, thres_nms):
    preds_filtered = []
    for img_preds in preds:
        pred_bboxes = img_preds['predictions']
        pred_hois = img_preds['hoi_prediction']
        all_triplets = {}
        for index, pred_hoi in enumerate(pred_hois):
            triplet = str(pred_bboxes[pred_hoi['subject_id']]['category_id']) + '_' + \
                        str(pred_bboxes[pred_hoi['object_id']]['category_id']) + '_' + str(pred_hoi['category_id'])

            if triplet not in all_triplets:
                all_triplets[triplet] = {'subs':[], 'objs':[], 'scores':[], 'indexes':[]}
            all_triplets[triplet]['subs'].append(pred_bboxes[pred_hoi['subject_id']]['bbox'])
            all_triplets[triplet]['objs'].append(pred_bboxes[pred_hoi['object_id']]['bbox'])
            all_triplets[triplet]['scores'].append(pred_hoi['score'])
            all_triplets[triplet]['indexes'].append(index)

        all_keep_inds = []
        for triplet, values in all_triplets.items():
            subs, objs, scores = values['subs'], values['objs'], values['scores']
            keep_inds = pairwise_nms(np.array(subs), np.array(objs), np.array(scores), num_alpha, num_beta, thres_nms)

            keep_inds = list(np.array(values['indexes'])[keep_inds])
            all_keep_inds.extend(keep_inds)

        preds_filtered.append({
            #'filename': img_preds['file_names'],
            'predictions': pred_bboxes,
            'hoi_prediction': list(np.array(img_preds['hoi_prediction'])[all_keep_inds])
            })

    return preds_filtered
