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
from .vidhoi_video import build as build_vidhoi
from .ag_video import build as build_ag


def build_dataset(image_set, args):
    if args.dataset_file == "vidhoi":
        print("Building vidhoi dataset")
        return build_vidhoi(image_set, args)
    if args.dataset_file == "ag":
        print("Building action genome dataset")
        return build_ag(image_set, args)
    raise ValueError(f'dataset {args.dataset_file} not supported')
