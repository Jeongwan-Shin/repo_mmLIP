# mmLIP

Official code for **mmLIP**, which aligns mmWave radar point clouds with the CLIP language space.

mmLIP is trained in two stages:

| Stage | What is trained | Entry point |
|---|---|---|
| 0. Pose pre-training | Point Transformer + cross-attention joint decoder, 3D pose regression on MARS / mRI / mmFI / mmBody / HuPR | `scripts/stage0_pretrain_pose.sh` |
| 1. mmLIP alignment | Point Transformer + alignment heads against a frozen CLIP text encoder, with the Point Confidence Loss (PCL) | `scripts/stage1_train_mmlip.sh` |

Stage 0 initialises the token encoder of Stage 1.

## Installation

```bash
pip install -r requirements.txt
```

CLIP ViT-B/32 is downloaded from the Hugging Face Hub on first use.

## Data

Every frame is an `.npz` file whose radar points are `(N, 5)`: `[x, y, z, doppler, intensity]`. Zero rows are treated as padding. Put the datasets under `data/`, or point `DATA_ROOT` / `*_DIR` at them:

```
data/
├── annotations/
│   └── mm_actions_text_86.jsonl      # 1,978 action segments, 86 actions; 5 GPT-4.1 sentences + QA/ActionRec/LimbFocus texts
├── split_MARS/{train,test}/*.npz          # Stage 0
├── HuPR/{train,test}/**/*.npz             # Stage 0
├── split_mRI/<01..20>/<frame>.npz         # Stages 0-1
├── split_mmFI/<S01..S40>/<frame>.npz      # Stages 0-1
└── mmBody_pointcloud/{train,test}/<sequence>/frame_<i>.npz   # Stages 0-1
```

Stage 1 holds out one random segment per action as the test set (86 segments, seed 42).

## Training

```bash
bash scripts/stage0_pretrain_pose.sh   # -> checkpoints/stage0/pose_crossdec.pt
bash scripts/stage1_train_mmlip.sh     # -> checkpoints/stage1/mmlip_best.pt
```

Extra arguments are forwarded to the Python entry point, e.g. `bash scripts/stage1_train_mmlip.sh --epochs 50`. Run `python tools/<script>.py --help` to list all options.

## Pretrained model

Weights are on the Hugging Face Hub: [`jeongwanshin/mmLIP`](https://huggingface.co/jeongwanshin/mmLIP).

```python
from mmlip.models import MMLIP

model = MMLIP.from_pretrained("jeongwanshin/mmLIP").eval()

# points: (B, P, 5) zero-padded clouds, z-scored per frame on xyz; mask: (B, P), True = valid point
radar_emb = model.encode_points(points, mask)                       # (B, 512), L2-normalised
text_emb = model.encode_text_cls(["The person is doing a T-Pose."], "cpu")
similarity = radar_emb @ text_emb.T
```

A checkpoint you trained yourself loads with `model.load_checkpoint("checkpoints/stage1/mmlip_best.pt")`.

[`notebook/inference_demo.ipynb`](notebook/inference_demo.ipynb) runs this on 10 radar frames of an mmFI *Front Lunge* shipped with the repo (`notebook/data/example/`). It ranks 100 candidate sentences (20 actions × 5) by cosine similarity and shows the top 5 (`pip install matplotlib jupyter`).

## Layout

```
mmlip/
├── models/
│   ├── point_transformer.py   # token encoder + Stage 0 PoseRegressorCrossDec
│   └── mmlip.py               # MMLIP: cross-modal / standalone / per-point heads + frozen CLIP
├── losses.py                  # contrastive loss with negative masking, Point Confidence Loss
├── data/
│   ├── pointcloud.py          # padding removal, per-frame z-score, batching
│   ├── pose_datasets.py       # Stage 0 datasets mapped to one 15-joint skeleton
│   └── text_radar.py          # Stage 1 radar-text pairs
├── retrieval.py               # Stage 1 per-epoch retrieval metrics
└── utils.py
tools/                         # training entry points (one per stage)
scripts/                       # paper configurations
```

## Citation

```bibtex
@inproceedings{
shin2026mmlip,
title={mm{LIP}: mmWave Radar-Language Interactive Pretraining via Point Confidence},
author={Jeongwan Shin and Jaehyeon Kim and Jae-Ho Choi},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=yh7GIsTnFh}
}
```
