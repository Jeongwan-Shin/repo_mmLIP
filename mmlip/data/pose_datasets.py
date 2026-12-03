"""
Stage 0 pose datasets: MARS, mRI, mmFI, mmBody, HuPR.

Every dataset is mapped to one 15-joint skeleton and returns
  points (N,5) float32  [x, y, z, doppler, intensity], zero padding removed
  label  (45,)  float32 flattened as [x(0..14), y(0..14), z(0..14)]

Unified joint order:
  0 pelvis, 1 neck, 2 head, 3 l_shoulder, 4 l_elbow, 5 l_wrist, 6 r_shoulder,
  7 r_elbow, 8 r_wrist, 9 l_hip, 10 l_knee, 11 l_ankle, 12 r_hip, 13 r_knee, 14 r_ankle
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .pointcloud import apply_feature_norm, jitter, pad_points, remove_zero_padded_points

NUM_JOINTS = 15

# source joint index -> unified joint index
MARS_TO_STD = {0: 0, 18: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8,
               10: 9, 11: 10, 12: 11, 14: 12, 15: 13, 16: 14}
MMFI_TO_STD = {0: 0, 8: 1, 9: 2, 11: 3, 12: 4, 13: 5, 14: 6, 15: 7, 16: 8,
               4: 9, 5: 10, 6: 11, 1: 12, 2: 13, 3: 14}
# mRI (COCO-17) has no pelvis/neck: they are the hip / shoulder midpoints
MRI_TO_STD = {0: 2, 6: 3, 8: 4, 10: 5, 5: 6, 7: 7, 9: 8,
              12: 9, 14: 10, 16: 11, 11: 12, 13: 13, 15: 14}

# Cross-subject splits
MMFI_TRAIN_SUBJECTS = [f"S{i:02d}" for i in range(1, 41) if i not in (10, 20, 30, 40)]
MMFI_TEST_SUBJECTS = ["S10", "S20", "S30", "S40"]
MRI_TRAIN_SUBJECTS = [f"{i:02d}" for i in range(1, 21) if i not in (10, 20)]
MRI_TEST_SUBJECTS = ["10", "20"]

ALL_DATASETS = ["MARS", "mRI", "mmFI", "mmBody", "HuPR"]


def to_std_skeleton(keypoints: np.ndarray, mapping: Dict[int, int],
                    derive_pelvis_neck: bool = False) -> np.ndarray:
    """(3, J_src) keypoints -> flattened (45,) unified skeleton."""
    std = np.zeros((3, NUM_JOINTS))
    for src, dst in mapping.items():
        std[:, dst] = keypoints[:, src]
    if derive_pelvis_neck:
        std[:, 0] = (std[:, 9] + std[:, 12]) / 2   # pelvis = mid-hip
        std[:, 1] = (std[:, 3] + std[:, 6]) / 2    # neck = mid-shoulder
    return std.reshape(3 * NUM_JOINTS)


def _finish(points: np.ndarray, label: np.ndarray, feature_norm: str, augment: bool,
            pre_norm=None) -> Tuple[torch.Tensor, torch.Tensor]:
    points = remove_zero_padded_points(points)
    if points.shape[0] == 0:
        points = np.zeros((1, 5))
    if pre_norm is not None:
        points = pre_norm(points)
    points = apply_feature_norm(points, feature_norm)
    if augment:
        points = jitter(points)
    return torch.tensor(points, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)


class _NpzPoseDataset(Dataset):
    augmentable = False  # whether --augment applies jitter to this dataset

    def __init__(self, files: List[str], *, train: bool = True, augment: bool = False,
                 feature_norm: str = "per_sample_zscore"):
        self.files = files
        self.augment = bool(augment and train and self.augmentable)
        self.feature_norm = feature_norm

    def __len__(self):
        return len(self.files)


class MARSDataset(_NpzPoseDataset):
    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        points = d["feature"].copy().reshape(-1, 5)  # 8x8x5 grid
        label = to_std_skeleton(d["label"].copy().reshape(3, 19), MARS_TO_STD)
        return _finish(points, label, self.feature_norm, self.augment)


class MRIDataset(_NpzPoseDataset):
    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        points = d["feature"].copy().reshape(-1, 5)  # 14x14x5 grid
        label = d["label"].copy()[[0, 2, 1], :]      # source stores (x, z, y)
        label = to_std_skeleton(label, MRI_TO_STD, derive_pelvis_neck=True)
        return _finish(points, label, self.feature_norm, self.augment)


class MMFIDataset(_NpzPoseDataset):
    augmentable = True

    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        points = d["feature"].copy()[:, [1, 0, 2, 3, 4]]  # source swaps x / y
        label = d["label"].copy()
        label[:, 1] *= -1                                   # source skeleton is upside down
        label = to_std_skeleton(label[:, [0, 2, 1]].T, MMFI_TO_STD)
        return _finish(points, label, self.feature_norm, self.augment)


class MMBodyDataset(_NpzPoseDataset):
    augmentable = True

    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        points = d["feature"].copy()[:, :5]
        return _finish(points, d["label"], self.feature_norm, self.augment)


class HuPRDataset(_NpzPoseDataset):
    """2D labels (15,2) are lifted to (3,15) with z = 0 and scaled by label_scale."""

    def __init__(self, files, *, label_scale: float = 0.01, **kw):
        super().__init__(files, **kw)
        self.label_scale = float(label_scale)

    @staticmethod
    def _log_intensity(points):
        # HuPR intensity can be extremely large; compress it for stability
        points = points.astype(np.float32, copy=False)
        points[:, 4] = np.log1p(np.maximum(points[:, 4], 0.0))
        return points

    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        points = d["point"].copy().reshape(-1, 5)
        label = d["label"].copy().astype(np.float32)
        if label.shape == (15, 2):
            xyz = np.zeros((3, 15), dtype=np.float32)
            xyz[0:2, :] = label.T
            label = xyz.reshape(45)
        else:
            label = label.reshape(-1)
        label = label * self.label_scale
        return _finish(points, label, self.feature_norm, self.augment,
                       pre_norm=self._log_intensity)


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _npz_in(directory: str) -> List[str]:
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".npz"))


def _npz_walk(root: str, sort: bool = True) -> List[str]:
    files = [os.path.join(dp, f) for dp, _, fns in os.walk(root) for f in fns if f.endswith(".npz")]
    return sorted(files) if sort else files


def subject_split(root: str, train_subjects, test_subjects):
    train = [f for s in train_subjects for f in _npz_in(os.path.join(root, s))]
    test = [f for s in test_subjects for f in _npz_in(os.path.join(root, s))]
    return train, test


def build_pose_datasets(roots: Dict[str, str], *, feature_norm="per_sample_zscore",
                        augment=False, hupr_label_scale=0.01):
    """roots: dataset name -> root dir. Returns {name: (train_ds, test_ds)}.

    Expected layouts:
      MARS   root/{train,test}/*.npz
      mRI    root/<subject 01..20>/*.npz
      mmFI   root/<subject S01..S40>/*.npz
      mmBody root/{train,test}/**/*.npz
      HuPR   root/{train,test}/**/*.npz
    """
    kw = dict(feature_norm=feature_norm, augment=augment)
    out = {}
    for name, root in roots.items():
        if name == "MARS":
            tr, te = _npz_in(os.path.join(root, "train")), _npz_in(os.path.join(root, "test"))
            out[name] = (MARSDataset(tr, train=True, **kw), MARSDataset(te, train=False, **kw))
        elif name == "mRI":
            tr, te = subject_split(root, MRI_TRAIN_SUBJECTS, MRI_TEST_SUBJECTS)
            out[name] = (MRIDataset(tr, train=True, **kw), MRIDataset(te, train=False, **kw))
        elif name == "mmFI":
            tr, te = subject_split(root, MMFI_TRAIN_SUBJECTS, MMFI_TEST_SUBJECTS)
            out[name] = (MMFIDataset(tr, train=True, **kw), MMFIDataset(te, train=False, **kw))
        elif name == "mmBody":
            # os.walk order (unsorted), as in the original training run
            tr = _npz_walk(os.path.join(root, "train"), sort=False)
            te = _npz_walk(os.path.join(root, "test"), sort=False)
            out[name] = (MMBodyDataset(tr, train=True, **kw), MMBodyDataset(te, train=False, **kw))
        elif name == "HuPR":
            tr, te = _npz_walk(os.path.join(root, "train")), _npz_walk(os.path.join(root, "test"))
            hk = dict(kw, label_scale=hupr_label_scale)
            out[name] = (HuPRDataset(tr, train=True, **hk), HuPRDataset(te, train=False, **hk))
        else:
            raise ValueError(f"Unknown pose dataset: {name}")
    return out


def collate_pose(batch, *, max_points: int, label_dim: int = 45, min_points: int = 1):
    """Pad to max_points and drop clouds with fewer than min_points valid points.

    Returns (points (B,P,5), mask (B,P), labels (B,label_dim)); B may be 0.
    """
    batch = [(p, y) for p, y in batch if int(p.shape[0]) >= min_points]
    if not batch:
        return (torch.zeros((0, max_points, 5)), torch.zeros((0, max_points), dtype=torch.bool),
                torch.zeros((0, label_dim)))
    points, labels = zip(*batch)
    pts, mask = pad_points(points, max_points)
    return pts, mask, torch.stack([y.reshape(-1).float() for y in labels])
