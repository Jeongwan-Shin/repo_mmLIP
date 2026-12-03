<div align="center">

# mmLIP: mmWave Radar-Language Interactive Pretraining via Point Confidence

**Jeongwan Shin, Jaehyeon Kim, Jae-Ho Choi**

### NeurIPS 2026

[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f?style=for-the-badge&logo=githubpages&logoColor=white)](https://mmlip-project.github.io/)
[![Paper](https://img.shields.io/badge/OpenReview-Paper-8c1b13?style=for-the-badge)](https://openreview.net/forum?id=yh7GIsTnFh)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d?style=for-the-badge)](https://huggingface.co/jeongwanshin/mmLIP)
[![Demo](https://img.shields.io/badge/Jupyter-Demo-f37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebook/inference_demo.ipynb)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white)

</div>

<p align="center">
  <img src="assets/overview.png" alt="mmLIP overview: (1) radar point encoder trained with a token-level contrastive loss against a text encoder, (2) radar-language interactive pretraining with the Point Confidence Loss and its curriculum-style mixing schedule" width="100%">
</p>

## 📢 News

- mmLIP is accepted to **NeurIPS 2026**.
- Pretrained weights are released on the [Hugging Face Hub](https://huggingface.co/jeongwanshin/mmLIP).

## 🔍 Overview

mmLIP aligns **mmWave radar point clouds** with the **CLIP language space**, so a single radar frame can be matched against free-form text.

- **Radar point encoder**: a Point Transformer turns every radar point into a token; the radar embedding is a masked mean-pool of those tokens.
- **Radar-language pretraining**: radar tokens are aligned with a frozen CLIP ViT-B/32 text encoder through cross-modal and standalone contrastive losses.
- **Point Confidence Loss (PCL)**: each point is weighted by how well it matches any text in the batch, so clutter points count less. A curriculum moves from uniform weights (early epochs) to confidence weights (late epochs).

## 🛠️ Installation

```bash
git clone https://github.com/Jeongwan-Shin/repo_mmLIP.git
cd repo_mmLIP
pip install -r requirements.txt
```

CLIP ViT-B/32 and the mmLIP weights are downloaded from the Hugging Face Hub on first use.

## 🚀 Quick Start

```python
import numpy as np
import torch
from mmlip.data.pointcloud import clean_points, pad_points
from mmlip.models import MMLIP

model = MMLIP.from_pretrained("jeongwanshin/mmLIP").eval()

# one radar frame: (N, 5) points [x, y, z, doppler, intensity]
feat = np.load("notebook/data/example/mmfi_front_lunge/frame_132.npz")["feature"][:, [1, 0, 2, 3, 4]]
points, mask = pad_points([torch.from_numpy(clean_points(feat, "per_sample_zscore")).float()], max_points=196)

texts = ["The person is performing a Front lunge with the left leg forward.",
         "The person is doing a Squat with both legs bent.",
         "The person is holding a T-Pose with arms extended out to the sides."]
with torch.no_grad():
    radar_emb = model.encode_points(points, mask)       # (1, 512)
    text_emb = model.encode_text_cls(texts, "cpu")      # (3, 512)
print(radar_emb @ text_emb.T)                           # cosine similarity
```

📓 [`notebook/inference_demo.ipynb`](notebook/inference_demo.ipynb) ranks 100 candidate sentences for 10 frames of an mmFI *Front Lunge* and plots the top 5 (`pip install matplotlib jupyter`).

## 🏋️ Training

| Stage | What is trained | Command |
|---|---|---|
| 0. Pose pre-training | Point Transformer + cross-attention joint decoder (3D pose on MARS, mRI, mmFI, mmBody, HuPR) | `bash scripts/stage0_pretrain_pose.sh` |
| 1. mmLIP | Point Transformer + alignment heads with PCL, initialised from Stage 0 | `bash scripts/stage1_train_mmlip.sh` |

Extra arguments are forwarded to the Python entry point, e.g. `bash scripts/stage1_train_mmlip.sh --epochs 50`; `python tools/<script>.py --help` lists all options. A checkpoint you trained yourself loads with `model.load_checkpoint("checkpoints/stage1/mmlip_best.pt")`.

## 📁 Repository Structure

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
notebook/                      # inference demo + example radar frames
```

## 📝 Citation

If you find mmLIP useful, please cite:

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

## 🙏 Acknowledgements

This work builds on [CLIP](https://github.com/openai/CLIP) and the radar datasets [MARS](https://github.com/SizheAn/MARS), [mRI](https://sizhean.github.io/mri), [MM-Fi](https://ntu-aiot-lab.github.io/mm-fi), [mmBody](https://github.com/Chen3110/mmBody) and [HuPR](https://github.com/robert80203/HuPR-A-Benchmark-for-Human-Pose-Estimation-Using-Millimeter-Wave-Radar). We thank their authors for making them public.
