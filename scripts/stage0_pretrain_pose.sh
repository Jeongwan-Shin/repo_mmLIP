#!/usr/bin/env bash
# Stage 0: pose-regression pre-training of the Point Transformer (all five datasets).
# Set DATA_ROOT, or point each *_DIR at your own copy (see README "Data").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_ROOT="${DATA_ROOT:-data}"
python tools/train_pose.py \
  --mars_dir   "${MARS_DIR:-$DATA_ROOT/split_MARS}" \
  --mri_dir    "${MRI_DIR:-$DATA_ROOT/split_mRI}" \
  --mmfi_dir   "${MMFI_DIR:-$DATA_ROOT/split_mmFI}" \
  --mmbody_dir "${MMBODY_DIR:-$DATA_ROOT/mmBody_pointcloud}" \
  --hupr_dir   "${HUPR_DIR:-$DATA_ROOT/HuPR}" \
  --embed_dim 256 --num_layers 4 --num_heads 4 --dec_heads 4 \
  --label_mode root_relative --loss l1 --feature_norm per_sample_zscore \
  --sampling balanced --min_points 15 --max_points 196 \
  --epochs 100 --batch_size 128 --lr 1e-4 --min_lr 1e-6 --warmup_epochs 5 --weight_decay 1e-4 \
  --run_tag pose_crossdec --ckpt_dir checkpoints/stage0 --log_dir logs/stage0 "$@"
