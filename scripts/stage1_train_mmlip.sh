#!/usr/bin/env bash
# Stage 1: mmLIP radar-text alignment with Point Confidence Loss.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_ROOT="${DATA_ROOT:-data}"
python tools/train_mmlip.py \
  --actions_jsonl data/annotations/mm_actions_text_86.jsonl \
  --mmbody_dir "${MMBODY_DIR:-$DATA_ROOT/mmBody_pointcloud}" \
  --mmfi_dir   "${MMFI_DIR:-$DATA_ROOT/split_mmFI}" \
  --mri_dir    "${MRI_DIR:-$DATA_ROOT/split_mRI}" \
  --pretrained_ckpt "${POSE_CKPT:-checkpoints/stage0/pose_crossdec.pt}" \
  --embed_dim 256 --num_layers 4 --num_heads 4 --proj_dim 512 --cross_heads 4 \
  --aux_weight 0.4 --pcl_weight 0.3 --pcl_warmup_epochs 30 --conf_temp 1.0 \
  --epochs 100 --batch_size 64 --lr 1e-4 --min_lr 1e-6 --warmup_epochs 10 --weight_decay 1e-4 \
  --max_points 196 --min_points 15 --feature_norm per_sample_zscore \
  --run_tag mmlip --ckpt_dir checkpoints/stage1 --log_dir logs/stage1 "$@"
