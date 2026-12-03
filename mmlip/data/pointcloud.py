"""Point-cloud preprocessing shared by all stages. Points are (N,5): [x, y, z, doppler, intensity]."""

from __future__ import annotations

import numpy as np
import torch


def remove_zero_padded_points(pc: np.ndarray) -> np.ndarray:
    return pc[~np.all(pc == 0, axis=1)]


def apply_feature_norm(points: np.ndarray, mode: str) -> np.ndarray:
    """'none' or 'per_sample_zscore' (z-score xyz within one frame; doppler/intensity untouched)."""
    if mode in (None, "", "none"):
        return points
    if mode == "per_sample_zscore":
        xyz = points[:, :3]
        mu = xyz.mean(axis=0, keepdims=True)
        std = np.maximum(xyz.std(axis=0, keepdims=True), 1e-6)
        points = points.copy()
        points[:, :3] = (xyz - mu) / std
        return points
    raise ValueError(f"Unknown feature_norm mode: {mode}")


def clean_points(points: np.ndarray, feature_norm: str) -> np.ndarray:
    """Drop zero padding, keep at least one point, then normalize."""
    points = remove_zero_padded_points(points)
    if points.shape[0] == 0:
        points = np.zeros((1, 5), dtype=np.float32)
    return apply_feature_norm(points, feature_norm)


def jitter(points: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    """Gaussian noise on xyz (train-time augmentation)."""
    noisy = points.copy()
    noisy[:, :3] += np.random.normal(0.0, sigma, size=(points.shape[0], 3))
    return noisy


def pad_points(points_list, max_points: int):
    """List of (N_i,F) tensors -> padded (B,max_points,F) tensor + (B,max_points) bool mask."""
    feat_dim = int(points_list[0].shape[-1]) if points_list else 5
    pts = torch.zeros((len(points_list), max_points, feat_dim), dtype=torch.float32)
    mask = torch.zeros((len(points_list), max_points), dtype=torch.bool)
    for i, p in enumerate(points_list):
        n = min(int(p.shape[0]), max_points)
        pts[i, :n] = p[:n]
        mask[i, :n] = True
    return pts, mask
