"""
Stage 0: pre-train the Point Transformer on 3D pose regression.

Trains PoseRegressorCrossDec on MARS / mRI / mmFI / mmBody / HuPR together and
saves one checkpoint whose `token_encoder.*` weights initialise mmLIP (Stage 1).

  python tools/train_pose.py --mars_dir ... --mri_dir ... --mmfi_dir ... \
      --mmbody_dir ... --hupr_dir ... --run_tag pose_crossdec
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmlip.data.pose_datasets import ALL_DATASETS, build_pose_datasets, collate_pose
from mmlip.models import PointTransformerConfig, PoseRegressorCrossDec, PoseRegressorCrossDecConfig
from mmlip.utils import cosine_with_warmup, progress, setup_log


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    for name in ALL_DATASETS:
        g.add_argument(f"--{name.lower()}_dir", default=None, help=f"{name} root (skipped if unset)")
    g.add_argument("--hupr_label_scale", type=float, default=0.01)
    g.add_argument("--feature_norm", default="per_sample_zscore", choices=["none", "per_sample_zscore"])
    g.add_argument("--augment", action="store_true", help="xyz jitter on mmFI / mmBody train frames")
    g.add_argument("--max_points", type=int, default=196)
    g.add_argument("--min_points", type=int, default=15, help="drop frames with fewer valid points")
    g.add_argument("--sampling", default="balanced", choices=["proportional", "balanced"],
                   help="balanced: every dataset contributes equally per epoch")

    g = p.add_argument_group("model")
    g.add_argument("--embed_dim", type=int, default=256)
    g.add_argument("--num_layers", type=int, default=4)
    g.add_argument("--num_heads", type=int, default=4)
    g.add_argument("--mlp_ratio", type=float, default=2.0)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--dec_heads", type=int, default=4)
    g.add_argument("--dec_dropout", type=float, default=0.1)

    g = p.add_argument_group("optimisation")
    g.add_argument("--label_mode", default="root_relative", choices=["absolute", "root_relative"])
    g.add_argument("--loss", default="l1", choices=["mse", "l1", "smoothl1"])
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--batch_size", type=int, default=128)
    g.add_argument("--eval_batch_size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--min_lr", type=float, default=1e-6)
    g.add_argument("--warmup_epochs", type=int, default=5)
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    g = p.add_argument_group("output")
    g.add_argument("--run_tag", default="pose_crossdec")
    g.add_argument("--ckpt_dir", default="checkpoints/stage0")
    g.add_argument("--log_dir", default="logs/stage0")
    return p.parse_args()


def root_relative(y: torch.Tensor) -> torch.Tensor:
    """Subtract the pelvis (joint 0) from every joint. y: (B, 3*J) laid out as [x.., y.., z..]."""
    y3 = y.view(y.shape[0], 3, -1)
    return (y3 - y3[:, :, :1]).reshape(y.shape[0], -1)


@torch.no_grad()
def evaluate(model, loader, device, label_mode):
    """MPJPE on the training target, and MPJPE2 after aligning both poses at the pelvis."""
    model.eval()
    sums = dict(se=0.0, ae=0.0, mpjpe=0.0, mpjpe2=0.0)
    n_elem = n_joint = n_samp = 0
    for pts, mask, y in loader:
        if pts.shape[0] == 0:
            continue
        pts, mask, y = pts.to(device), mask.to(device), y.to(device)
        if label_mode == "root_relative":
            y = root_relative(y)
        pred = model(pts, mask)
        diff = pred - y
        sums["se"] += float((diff ** 2).sum())
        sums["ae"] += float(diff.abs().sum())
        p3, y3 = pred.view(y.shape[0], 3, -1), y.view(y.shape[0], 3, -1)
        sums["mpjpe"] += float(torch.linalg.norm(p3 - y3, dim=1).sum())
        sums["mpjpe2"] += float(torch.linalg.norm(
            (p3 - p3[:, :, :1]) - (y3 - y3[:, :, :1]), dim=1).sum())
        n_elem += y.numel()
        n_joint += y3.shape[0] * y3.shape[2]
        n_samp += y.shape[0]
    nan = float("nan")
    return {
        "mse": sums["se"] / n_elem if n_elem else nan,
        "mae": sums["ae"] / n_elem if n_elem else nan,
        "mpjpe": sums["mpjpe"] / n_joint if n_joint else nan,
        "mpjpe2": sums["mpjpe2"] / n_joint if n_joint else nan,
        "n": n_samp,
    }


def main():
    args = parse_args()
    setup_log(args.log_dir, args.run_tag)

    roots = {name: getattr(args, f"{name.lower()}_dir") for name in ALL_DATASETS}
    for name, root in roots.items():
        if root and not os.path.isdir(root):
            raise FileNotFoundError(f"--{name.lower()}_dir {root} does not exist")
    roots = {k: v for k, v in roots.items() if v}
    if not roots:
        raise SystemExit("Give at least one dataset root, e.g. --mmfi_dir")
    datasets = build_pose_datasets(roots, feature_norm=args.feature_norm, augment=args.augment,
                                   hupr_label_scale=args.hupr_label_scale)
    for name, (tr, te) in datasets.items():
        print(f"[data] {name:6s} train={len(tr):,} test={len(te):,}")

    train_splits = [tr for tr, _ in datasets.values()]
    train_ds = ConcatDataset(train_splits)
    sampler = None
    if args.sampling == "balanced" and len(train_splits) > 1:
        # inverse-frequency weights: each dataset gets the same total mass
        weights = [1.0 / len(ds) for ds in train_splits for _ in range(len(ds))]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    collate = partial(collate_pose, max_points=args.max_points, min_points=args.min_points)
    loader_kw = dict(num_workers=args.num_workers, collate_fn=collate,
                     pin_memory=args.device.startswith("cuda"),
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, **loader_kw)
    eval_loaders = {name: DataLoader(te, batch_size=args.eval_batch_size, shuffle=False, **loader_kw)
                    for name, (_, te) in datasets.items()}

    device = torch.device(args.device)
    model = PoseRegressorCrossDec(PoseRegressorCrossDecConfig(
        encoder=PointTransformerConfig(
            in_dim=5, embed_dim=args.embed_dim, num_layers=args.num_layers,
            num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, dropout=args.dropout),
        dec_heads=args.dec_heads, dec_dropout=args.dec_dropout)).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = cosine_with_warmup(optim, total_steps=args.epochs * steps_per_epoch,
                                   warmup_steps=args.warmup_epochs * steps_per_epoch,
                                   base_lr=args.lr, min_lr=args.min_lr)
    criterion = {"mse": nn.MSELoss(), "l1": nn.L1Loss(), "smoothl1": nn.SmoothL1Loss()}[args.loss]

    print(f"[info] device={device} train_batches={steps_per_epoch}")
    for epoch in range(args.epochs):
        model.train()
        pbar = progress(train_loader, desc=f"train {epoch + 1}/{args.epochs}", unit="b")
        for pts, mask, y in pbar:
            if pts.shape[0] == 0:
                continue
            pts, mask, y = pts.to(device), mask.to(device), y.to(device)
            if args.label_mode == "root_relative":
                y = root_relative(y)
            loss = criterion(model(pts, mask), y)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            scheduler.step()
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=float(loss), lr=optim.param_groups[0]["lr"])

        metrics = {name: evaluate(model, dl, device, args.label_mode) for name, dl in eval_loaders.items()}
        print(f"\n[epoch {epoch + 1}] test metrics")
        for name, m in metrics.items():
            print(f"- {name:6s} | mpjpe2={m['mpjpe2']:.6f}  mpjpe={m['mpjpe']:.6f}  "
                  f"mse={m['mse']:.6f}  mae={m['mae']:.6f}  n={m['n']}")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    path = os.path.join(args.ckpt_dir, f"{args.run_tag}.pt")
    torch.save({"epoch": args.epochs, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "metrics_by_dataset": metrics, "args": vars(args)}, path)
    print(f"[info] saved {path}")


if __name__ == "__main__":
    main()
