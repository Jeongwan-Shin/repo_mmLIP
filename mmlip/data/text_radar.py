"""
Radar-text pairs for Stage 1 (alignment).

Each JSONL line is one action segment, e.g.

  {"key": "sequence_0:0-100:T-Pose",
   "annotation": {"action": "T-Pose", "body_part": {"left arm": false, ...}},
   "sentences": [5 GPT-4.1 paraphrases],
   "ActionRec": "The action being performed is T-Pose",
   "QA": "Which action is represented by this point cloud? T-Pose",
   "QA-LimbFocus": ["Which single body part is primarily moving in this action? none"],
   "info": {"from": "mmbody", "mode": "train", "segment": "sequence_0", "frame": "0-100"}}

A sample draws one radar frame from the segment (random in training, the middle
frame at test time) and pairs it with a text of one of the four TEXT_TYPES.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from .pointcloud import clean_points, pad_points

TEXT_TYPES = ["sentences", "QA", "ActionRec", "QA-LimbFocus"]
BODY_PARTS = ["left arm", "right arm", "left leg", "right leg"]
MMFI_FRAMES_PER_ACTION = 297


@dataclass
class ActionEntry:
    key: str
    source: str        # mmbody | mmfi | mri
    mode: str
    segment: str
    frame_start: int
    frame_end: int
    action: str
    body_part: Dict[str, bool]
    sentences: List[str]
    qa: str
    action_rec: str
    qa_limb_focus: List[str]


def build_entries(path: str) -> List[ActionEntry]:
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            info = obj.get("info", {})
            fr = info.get("frame", "0-0").split("-")
            entries.append(ActionEntry(
                key=obj["key"], source=info.get("from", ""), mode=info.get("mode", "train"),
                segment=info.get("segment", ""),
                frame_start=int(fr[0]), frame_end=int(fr[1]) if len(fr) > 1 else int(fr[0]),
                action=obj["annotation"]["action"], body_part=obj["annotation"]["body_part"],
                sentences=obj["sentences"], qa=obj["QA"],
                action_rec=obj["ActionRec"], qa_limb_focus=obj["QA-LimbFocus"],
            ))
    return entries


def split_entries(entries: List[ActionEntry], seed: int = 42):
    """Hold out one random segment per action as the test set (86 actions -> 86 test entries)."""
    rng = random.Random(seed)
    by_action: Dict[str, List[ActionEntry]] = {}
    for e in entries:
        by_action.setdefault(e.action, []).append(e)
    train, test = [], []
    for group in by_action.values():
        chosen = rng.choice(group)
        test.append(chosen)
        train.extend(e for e in group if e is not chosen)
    return train, test


class TextRadarDataset(Dataset):
    """Returns (points (N,5) float32 tensor, entry index)."""

    def __init__(self, entries: List[ActionEntry], mmbody_dir: str, mmfi_dir: str, mri_dir: str,
                 *, train: bool = True, feature_norm: str = "per_sample_zscore"):
        self.entries = entries
        self.mmfi_dir = mmfi_dir
        self.mri_dir = mri_dir
        self.train = train
        self.feature_norm = feature_norm

        # mmBody frames live under {train,test}/<sequence>/frame_<i>.npz
        self._mmbody_index = {}
        for split in ("train", "test"):
            root = os.path.join(mmbody_dir, split)
            if not os.path.isdir(root):
                continue
            for dp, _, fns in os.walk(root):
                for fn in fns:
                    if fn.endswith(".npz"):
                        full = os.path.join(dp, fn)
                        self._mmbody_index[os.path.relpath(full, root)] = full

    def __len__(self):
        return len(self.entries)

    def _resolve(self, e: ActionEntry, fi: int):
        if e.source == "mmbody":
            fn = f"frame_{fi}.npz"
            path = self._mmbody_index.get(os.path.join(e.segment, fn))
            if path is None:
                # segments like "lab1_sequence_1" are stored as lab1/sequence_1
                sep = "_sequence_"
                idx = e.segment.rfind(sep)
                if idx >= 0:
                    seg = os.path.join(e.segment[:idx], "sequence_" + e.segment[idx + len(sep):])
                    path = self._mmbody_index.get(os.path.join(seg, fn))
            return path
        if e.source == "mmfi":
            # segment "E01_S01_A01": frames of all actions of one subject are numbered globally
            p = e.segment.split("_")
            gi = (int(p[2][1:]) - 1) * MMFI_FRAMES_PER_ACTION + fi
            path = os.path.join(self.mmfi_dir, p[1], f"{gi}.npz")
            return path if os.path.isfile(path) else None
        if e.source == "mri":
            sn = int(e.segment.split("_")[0].replace("subject", ""))
            path = os.path.join(self.mri_dir, f"{sn:02d}", f"{fi}.npz")
            return path if os.path.isfile(path) else None
        return None

    def _load(self, path: str, source: str) -> np.ndarray:
        d = np.load(path, allow_pickle=True)
        if source == "mmbody":
            feat = d["feature"].copy()[:, :5]
        elif source == "mmfi":
            feat = d["feature"].copy()[:, [1, 0, 2, 3, 4]]  # source swaps x / y
        elif source == "mri":
            feat = d["feature"].copy().reshape(-1, 5)
        else:
            raise ValueError(source)
        return clean_points(feat, self.feature_norm).astype(np.float32)

    def __getitem__(self, idx):
        e = self.entries[idx]
        fi = random.randint(e.frame_start, e.frame_end) if self.train else (e.frame_start + e.frame_end) // 2
        path = self._resolve(e, fi)
        if path is None:
            # fall back to the last frame of the segment that exists on disk
            for fi2 in range(e.frame_end, e.frame_start - 1, -1):
                path = self._resolve(e, fi2)
                if path:
                    break
        pts = torch.from_numpy(self._load(path, e.source)) if path else torch.zeros((1, 5))
        return pts, idx


def collate_text_radar(batch, max_points: int = 196, min_points: int = 15):
    """Pad clouds and drop those with fewer than min_points. Returns (points, mask, entry indices)."""
    batch = [(p, i) for p, i in batch if p.shape[0] >= min_points]
    if not batch:
        return torch.zeros((0, max_points, 5)), torch.zeros((0, max_points), dtype=torch.bool), []
    points, indices = zip(*batch)
    pts, mask = pad_points(points, max_points)
    return pts, mask, list(indices)


def select_texts(entries: List[ActionEntry], indices, text_type: str, train: bool = True) -> List[str]:
    texts = []
    for i in indices:
        e = entries[i]
        if text_type == "sentences":
            texts.append(random.choice(e.sentences) if train else e.sentences[0])
        elif text_type == "QA":
            texts.append(e.qa)
        elif text_type == "ActionRec":
            texts.append(e.action_rec)
        elif text_type == "QA-LimbFocus":
            texts.append(random.choice(e.qa_limb_focus) if train else e.qa_limb_focus[0])
        else:
            raise ValueError(text_type)
    return texts


def build_negative_mask(entries: List[ActionEntry], indices, text_type: str):
    """(B,B) bool mask of valid negatives, or None when every pair is a valid negative.

    QA / ActionRec texts are identical for samples of the same action, and
    QA-LimbFocus texts for samples sharing a moving limb, so those pairs are
    not treated as negatives.
    """
    B = len(indices)
    if text_type in ("QA", "ActionRec"):
        keys = [{entries[i].action} for i in indices]
    elif text_type == "QA-LimbFocus":
        keys = [{p for p, v in entries[i].body_part.items() if v} or {"none"} for i in indices]
    else:
        return None
    mask = torch.ones(B, B, dtype=torch.bool)
    for i in range(B):
        for j in range(B):
            if i != j and keys[i] & keys[j]:
                mask[i, j] = False
    return mask
