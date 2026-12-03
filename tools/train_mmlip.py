"""
Stage 1: train mmLIP (radar-text alignment with Point Confidence Loss).

Each batch draws one text type at random (sentences / QA / ActionRec /
QA-LimbFocus). After every epoch the radar-only embedding is evaluated by
retrieval on the held-out entries, and the best R@10 checkpoint is kept.

  python tools/train_mmlip.py --actions_jsonl data/annotations/mm_actions_text_86.jsonl \
      --mmbody_dir ... --mmfi_dir ... --mri_dir ... \
      --pretrained_ckpt checkpoints/stage0/pose_crossdec.pt
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from functools import partial

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmlip.data import (TEXT_TYPES, TextRadarDataset, build_entries, build_negative_mask,
                        collate_text_radar, select_texts, split_entries)
from mmlip.models import MMLIP, MMLIPConfig, load_token_encoder
from mmlip.retrieval import evaluate_retrieval
from mmlip.utils import cosine_with_warmup, progress, setup_log


def add_data_args(p):
    g = p.add_argument_group("data")
    g.add_argument("--actions_jsonl", default="data/annotations/mm_actions_text_86.jsonl")
    g.add_argument("--mmbody_dir", required=True, help="mmBody point clouds: {train,test}/<seq>/frame_<i>.npz")
    g.add_argument("--mmfi_dir", required=True, help="mmFI point clouds: <S01..S40>/<frame>.npz")
    g.add_argument("--mri_dir", required=True, help="mRI point clouds: <01..20>/<frame>.npz")
    g.add_argument("--feature_norm", default="per_sample_zscore")
    g.add_argument("--max_points", type=int, default=196)
    g.add_argument("--min_points", type=int, default=15)
    return g


def add_model_args(p):
    g = p.add_argument_group("model")
    g.add_argument("--embed_dim", type=int, default=256)
    g.add_argument("--num_layers", type=int, default=4)
    g.add_argument("--num_heads", type=int, default=4)
    g.add_argument("--proj_dim", type=int, default=512)
    g.add_argument("--cross_heads", type=int, default=4)
    return g


def build_model(args) -> MMLIP:
    return MMLIP(MMLIPConfig(
        embed_dim=args.embed_dim, num_layers=args.num_layers, num_heads=args.num_heads,
        proj_dim=args.proj_dim, cross_heads=args.cross_heads,
        aux_weight=getattr(args, "aux_weight", 0.4), pcl_weight=getattr(args, "pcl_weight", 0.3),
        warmup_epochs=getattr(args, "pcl_warmup_epochs", 30),
        conf_temp=getattr(args, "conf_temp", 1.0)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    g = add_model_args(p)
    g.add_argument("--pretrained_ckpt", default="", help="Stage 0 checkpoint for the token encoder")

    g = p.add_argument_group("loss")
    g.add_argument("--aux_weight", type=float, default=0.4, help="weight of the standalone-pool loss")
    g.add_argument("--pcl_weight", type=float, default=0.3, help="weight of the point confidence loss")
    g.add_argument("--pcl_warmup_epochs", type=int, default=30, help="PCL curriculum length")
    g.add_argument("--conf_temp", type=float, default=1.0)
    g.add_argument("--text_types", default="all", help="all | CSV of " + ",".join(TEXT_TYPES))

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--batch_size", type=int, default=64)
    g.add_argument("--eval_batch_size", type=int, default=64)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--min_lr", type=float, default=1e-6)
    g.add_argument("--warmup_epochs", type=int, default=10, help="LR warm-up")
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--grad_clip", type=float, default=0.0, help="0 disables (paper setting)")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    g = p.add_argument_group("output")
    g.add_argument("--run_tag", default="mmlip")
    g.add_argument("--ckpt_dir", default="checkpoints/stage1")
    g.add_argument("--log_dir", default="logs/stage1")
    return p.parse_args()


def main():
    args = parse_args()
    setup_log(args.log_dir, args.run_tag)

    text_types = TEXT_TYPES if args.text_types == "all" else [t.strip() for t in args.text_types.split(",")]
    print(f"[info] text_types: {text_types}")

    all_entries = build_entries(args.actions_jsonl)
    train_entries, test_entries = split_entries(all_entries)
    print(f"[info] entries: total={len(all_entries)} train={len(train_entries)} test={len(test_entries)}")

    ds_kw = dict(mmbody_dir=args.mmbody_dir, mmfi_dir=args.mmfi_dir, mri_dir=args.mri_dir,
                 feature_norm=args.feature_norm)
    train_ds = TextRadarDataset(train_entries, train=True, **ds_kw)
    test_ds = TextRadarDataset(test_entries, train=False, **ds_kw)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=partial(collate_text_radar, max_points=args.max_points, min_points=args.min_points),
        pin_memory=True, persistent_workers=args.num_workers > 0)

    model = build_model(args)
    if args.pretrained_ckpt:
        load_token_encoder(model.token_encoder, args.pretrained_ckpt)
    device = torch.device(args.device)
    model = model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]  # everything except frozen CLIP
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    spe = len(train_loader)
    scheduler = cosine_with_warmup(optim, total_steps=args.epochs * spe,
                                   warmup_steps=args.warmup_epochs * spe,
                                   base_lr=args.lr, min_lr=args.min_lr)
    print(f"[info] trainable={sum(p.numel() for p in params):,} device={device} "
          f"epochs={args.epochs} bs={args.batch_size}")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_r10 = 0.0
    for epoch in range(args.epochs):
        model.set_epoch(epoch)
        model.train()
        pbar = progress(train_loader, desc=f"train {epoch + 1}/{args.epochs}", unit="b")
        for pts, mask, indices in pbar:
            if pts.shape[0] == 0:
                continue
            pts, mask = pts.to(device), mask.to(device)

            text_type = random.choice(text_types)
            texts = select_texts(train_entries, indices, text_type, train=True)
            neg_mask = build_negative_mask(train_entries, indices, text_type)
            out = model(pts, mask, texts, neg_mask)

            optim.zero_grad(set_to_none=True)
            out["loss"].backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optim.step()
            scheduler.step()

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(type=text_type[:4], **{k: f"{float(v):.4f}" for k, v in out.items()})

        model.eval()
        metrics = evaluate_retrieval(test_entries, all_entries, test_ds, device,
                                     model.encode_points, model.encode_text_cls,
                                     max_points=args.max_points, batch_size=args.eval_batch_size,
                                     desc=f"eval {epoch + 1}/{args.epochs}")
        print(f"\n[epoch {epoch + 1}] R@1={metrics['R@1']:.4f}  R@5={metrics['R@5']:.4f}  "
              f"R@10={metrics['R@10']:.4f}  QA={metrics['QA@1']:.4f}  AR={metrics['AR@1']:.4f}  "
              f"Limb={metrics['Limb_acc']:.4f}")

        ckpt = {"epoch": epoch + 1, "model_state_dict": model.trainable_state_dict(),
                "metrics": metrics, "config": vars(model.cfg)}
        if metrics["R@10"] > best_r10:
            best_r10 = metrics["R@10"]
            torch.save(ckpt, os.path.join(args.ckpt_dir, f"{args.run_tag}_best.pt"))
            print(f"[info] new best R@10={best_r10:.4f}")

    torch.save(ckpt, os.path.join(args.ckpt_dir, f"{args.run_tag}_final.pt"))
    print("[info] saved final")


if __name__ == "__main__":
    main()
