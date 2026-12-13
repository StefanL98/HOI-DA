<h1 align="center">HOI-DA: Persistent Pair Slots for Joint Detection and Anticipation of Video Human-Object Interactions</h1>

<p align="center">
  <a href="https://github.com/StefanL98">Yuanhao_Luo</a>, <a href="https://github.com/Kratos-Wen">Di Wen</a>, Kunyu Peng, Ruiping Liu,<br>
  Junwei Zheng, Yufan Chen, Jiale Wei, Rainer Stiefelhagen
</p>

<p align="center">
  <a href="#highlights">Highlights</a> · <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> · <a href="#datasets">Datasets</a> ·
  <a href="#training">Training</a> · <a href="#evaluation">Evaluation</a>
</p>

This repository contains the official implementation of the paper "HOI-DA: Persistent Pair Slots for Joint Detection and Anticipation of Video Human-Object Interactions" accepted to AAAI2027.

## Highlights

**HOI-DA** is a unified one-stage model for video human–object interaction detection and anticipation. It maintains persistent pair slots and jointly learns to ground present interactions and predict future interactions. Future annotations provide supervision during training, and inference uses only the observed clip.

<p align="center">
  <img src="assets/hoi-da-architecture.png" width="100%" alt="HOI-DA architecture with visual and text encoders, a pair-slot instance decoder, and present and future interaction decoders.">
</p>

**DETAnt-HOI** is a source-aligned benchmark derived from VidHOI and Action Genome. It links interactions at multiple future horizons to the human–object pairs grounded at the last observed frame.

<p align="center">
  <img src="assets/detant-hoi-tracking.png" width="100%" alt="Two VidHOI sequences showing persistent pair tracks through occlusion and camera motion. Red boxes mark the reinstated non-interactive keyframes.">

</p>

## Results

Selected comparisons from the paper’s main results table. Detection is scored at the observation boundary. Anticipation is scored for the same boundary-grounded pairs at horizons 1, 3, 5, and 7.

### VidHOI Components

Anticipation horizons are measured in seconds. HOI-DA improves Full detection mAP by **2.05 points** over the strongest evaluated baseline and leads at all four anticipation horizons.

| Model | Det. Full | Det. Rare | Det. Non-rare | Ant. 1 s | Ant. 3 s | Ant. 5 s | Ant. 7 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaze-Tran | 6.12 | 2.81 | 10.42 | 5.92 | 6.21 | 6.41 | 6.54 |
| RLIPv2-ParSeDA+LSTM | 13.47 | 8.52 | 20.28 | 13.23 | 12.78 | 13.25 | 13.95 |
| HOICLIP+LSTM | 14.78 | 8.20 | **23.81** | 14.95 | 14.62 | 15.84 | 15.37 |
| **HOI-DA** | **16.83** | **12.32** | 22.69 | **16.64** | **16.32** | **16.82** | **18.86** |

The VidHOI row for HOI-DA uses the seed-42 checkpoint selected by detection mAP on the evaluation split, as reported in the paper.

### Action Genome Components

Anticipation horizons count subsequent annotated keyframes. HOI-DA reaches **9.70 Full detection mAP**, 2.71 points above Gaze-Tran. HOICLIP+LSTM leads in detection and at all four anticipation horizons.

| Model | Det. Full | Ant. h=1 | Ant. h=3 | Ant. h=5 | Ant. h=7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaze-Tran | 6.99 | 5.01 | 4.44 | 4.28 | 4.34 |
| RLIPv2-ParSeDA+LSTM | 9.15 | 9.37 | 8.78 | 8.48 | 8.05 |
| HOICLIP+LSTM | **10.05** | **9.81** | **9.20** | **8.75** | **8.39** |
| **HOI-DA** | 9.70 | 9.22 | 8.48 | 8.08 | 7.60 |

## Installation

Our code was built on Linux with Python >= 3.10.

1. Create the environment.

   We recommend you to use Anaconda to create a [conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html):

   ```bash
   conda create -n hoi-da python=3.10
   conda activate hoi-da
   ```

2. Install PyTorch 2.9.0 and torchvision 0.24.0 from [here](https://pytorch.org/get-started/previous-versions/#v290). Choose the wheel that matches your CUDA toolkit. For example,

   ```bash
   python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
   ```

3. Install the remaining [dependencies](requirements.txt).

   ```bash
   python -m pip install -r requirements.txt
   ```

## Datasets

### VidHOI

The videos of the VidHOI dataset can be downloaded [here](https://xdshang.github.io/docs/vidor.html#downloads). Follow this [guide](https://github.com/nizhf/hoi-prediction-gaze-transformer/blob/main/train.md#vidhoi) to extract frames and put them in `datasets/VidHOI/images`.

### Action Genome

The videos of the Action Genome dataset can be downloaded [here](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip). Follow the same [guide](https://github.com/nizhf/hoi-prediction-gaze-transformer/blob/main/train.md#action-genome) and extract frames to the directory `datasets/AG/images`.

### DETAnt-HOI Annotations

DETAnt-HOI restores intermediate positions in short gaps when the source annotations support the instance correspondence. For **VidHOI**, the additional instance annotations come from VidOR. For **Action Genome**, they come from its released annotations. Restored positions carry interaction targets only if the source explicitly annotates those interactions. Each video stays in its original split, and both components retain their original label spaces.

All frame-level annotations are converted to **HOI-A** format. The video metadata is stored in `meta_data.json`. All annotation files can be downloaded here. Place the downloaded files in `datasets/VidHOI/VidHOI_annotation/` and `datasets/AG/AG_annotation/`, respectively.

<!-- Add the full annotation download link once available. -->

```text
datasets/
|-- VidHOI/
|   |-- images/
|   `-- VidHOI_annotation/
|       |-- train_frame_hoia.json
|       |-- val_frame_hoia.json
|       |-- meta_data.json
|       |-- obj_categories.json
|       `-- pred_categories.json
`-- AG/
    |-- images/
    `-- AG_annotation/
        |-- train_frame_hoia.json
        |-- val_frame_hoia.json
        `-- meta_data.json
```

The [supplemental annotations](annotations/) directory contains supplemental corrected frames and metadata for both datasets. The training loaders expect the full `*_frame_hoia.json` files shown above.

For an example of how to convert annotations to HOI-A, see the [V-COCO converter in RLIPv2](https://github.com/JacobYuan7/RLIPv2/blob/main/convert_vcoco_annotations.py). Run this reference example from the RLIPv2 repository after preparing the [V-COCO files and `prior.pickle`](https://github.com/JacobYuan7/RLIPv2#2-v-coco). Use the preprocessing environment described in the RLIPv2 guide for this example. The DETAnt-HOI annotation files are already converted.

```bash
PYTHONPATH=data/v-coco python convert_vcoco_annotations.py \
  --load_path data/v-coco/data \
  --prior_path data/v-coco/prior.pickle \
  --save_path data/v-coco/annotations
```

<details>
<summary>Annotation utilities</summary>

Generate the VidHOI baseline files from `train_frame_annots.json` and `val_frame_annots.json`.

```bash
python scripts/annotations/build_vidhoi_wo_aug.py \
  --annotation-root /path/to/VidHOI_annotation \
  --output-dir /path/to/generated_annotations
```

Generate the Action Genome baseline files from the original `AG_source` annotation files.

```bash
python scripts/annotations/build_ag_wo_aug.py \
  --source-dir /path/to/AG_annotation/AG_source \
  --output-dir /path/to/generated_annotations
```

Both scripts produce `train_frame_hoia_wo_aug.json` and `val_frame_hoia_wo_aug.json`. To re-extract the supplemental corrections, pass the complete annotations and paired metadata to the extraction script.

```bash
python scripts/annotations/extract_corrected_annotations.py \
  --vidhoi-root /path/to/VidHOI_annotation \
  --ag-root /path/to/AG_annotation \
  --output-root /path/to/corrected_annotations
```

</details>

## Pre-trained Model

Download the pretrained model of the DETR detector from [here](https://github.com/facebookresearch/detr#model-zoo) and choose the checkpoint with the right backbone (ResNet-50, Swin-T, or Swin-L). Put the downloaded parameters in `params/`. The query embeddings will be converted automatically while training. You don't need to convert them by hand.

The paper uses the [ResNet-50 checkpoint](https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth).

For Swin-T or Swin-L configurations, choose the matching [Swin Transformer backbone weights](https://github.com/microsoft/Swin-Transformer#main-results-on-imagenet-with-pretrained-models). Set `BACKBONE` to `swin_tiny` or `swin_large` and `PRETRAINED_SWIN` to the downloaded backbone checkpoint. Use matching model initialization weights for `PRETRAINED`.

The language-guided semantic branch is based on the [RoBERTa parameters](https://huggingface.co/FacebookAI/roberta-base). Make the model available in the local Hugging Face cache before running the scripts.

## Training

After the preparation, you can start training with the following commands.

### VidHOI Components

```bash
DATA_ROOT=datasets/VidHOI PRETRAINED=params/detr-r50-e632da11.pth bash ./scripts/train_detant_vidhoi.sh
```

### Action Genome Components

```bash
DATA_ROOT=datasets/AG PRETRAINED=params/detr-r50-e632da11.pth bash ./scripts/train_detant_ag.sh
```

To **resume a training** run, append `--resume /path/to/checkpoint.pth` to the corresponding training command.

The trained parameters are provided here.

<!-- Add the trained HOI-DA checkpoint link once available. -->

## Evaluation

### VidHOI Components

```bash
DATA_ROOT=datasets/VidHOI bash ./scripts/eval_detant.sh /path/to/vidhoi-checkpoint.pth
```

### Action Genome Components

```bash
DATA_ROOT=datasets/AG NPROC_PER_NODE=1 bash ./scripts/train_detant_ag.sh --resume /path/to/ag-checkpoint.pth --eval
```

## Citation

```bibtex
@misc{hoi_da_2027,
  title  = {{HOI-DA}: Persistent Pair Slots for Joint Detection and Anticipation of Video Human-Object Interactions},
  author = {{Yuanhao\_Luo} and Wen, Di and Peng, Kunyu and Liu, Ruiping and
            Zheng, Junwei and Chen, Yufan and Wei, Jiale and Stiefelhagen, Rainer},
  year   = {2027}
}
```

## Acknowledgments

The implementation builds on [RLIPv2](https://github.com/JacobYuan7/RLIPv2) and [QPIC](https://github.com/hitachi-rd-cv/qpic). We thank the [Gaze-Tran authors](https://github.com/nizhf/hoi-prediction-gaze-transformer) for their dataset preparation instructions. We thank them for their well-organized code!
