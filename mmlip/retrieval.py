"""
Stage 1 evaluation: radar -> text retrieval with the radar-only embedding.

  R@K        gallery = every sentence of every test entry; hit if a top-K sentence has the GT action
  QA@K       gallery = one QA text per action
  AR@K       gallery = one ActionRec text per action
  Limb_acc   per body part, predict "moving" if its similarity is above the sample's median
"""

from __future__ import annotations

from typing import Callable, List

import torch

from .data.pointcloud import pad_points
from .data.text_radar import BODY_PARTS, ActionEntry
from .utils import progress


def _encode_texts(texts, encode_text_fn, device, batch_size):
    return torch.cat([encode_text_fn(texts[i:i + batch_size], device).cpu()
                      for i in range(0, len(texts), batch_size)], 0)


def _recall_at(sims, query_labels, gallery_labels, ks=(1, 5, 10)):
    hits = {k: 0 for k in ks}
    for i in range(sims.shape[0]):
        ranked = sims[i].argsort(descending=True)
        for k in ks:
            if query_labels[i] in [gallery_labels[j] for j in ranked[:k]]:
                hits[k] += 1
    return {k: v / sims.shape[0] for k, v in hits.items()}


@torch.no_grad()
def evaluate_retrieval(test_entries: List[ActionEntry], all_entries: List[ActionEntry], dataset,
                       device, encode_points_fn: Callable, encode_text_fn: Callable,
                       max_points=196, batch_size=64, desc="eval"):
    point_embeds, actions = [], []
    for i in progress(range(len(dataset)), desc=f"{desc} radar", unit="s"):
        pts, mask = pad_points([dataset[i][0]], max_points)
        point_embeds.append(encode_points_fn(pts.to(device), mask.to(device)).cpu())
        actions.append(test_entries[i].action)
    point_embeds = torch.cat(point_embeds, 0)

    sent_texts = [s for e in test_entries for s in e.sentences]
    sent_actions = [e.action for e in test_entries for _ in e.sentences]
    r = _recall_at(point_embeds @ _encode_texts(sent_texts, encode_text_fn, device, batch_size).T,
                   actions, sent_actions)

    unique_actions = sorted({e.action for e in all_entries})
    qa = [f"Which action is represented by this point cloud? {a}" for a in unique_actions]
    qa_r = _recall_at(point_embeds @ _encode_texts(qa, encode_text_fn, device, batch_size).T,
                      actions, unique_actions)
    ar = [f"The action being performed is {a}" for a in unique_actions]
    ar_r = _recall_at(point_embeds @ _encode_texts(ar, encode_text_fn, device, batch_size).T,
                      actions, unique_actions)

    limb_labels = BODY_PARTS + ["none"]
    limb_texts = [f"Which single body part is primarily moving in this action? {bp}" for bp in limb_labels]
    sims_limb = point_embeds @ _encode_texts(limb_texts, encode_text_fn, device, batch_size).T
    ok = total = 0
    for i, e in enumerate(test_entries):
        active = {p for p, v in e.body_part.items() if v} or {"none"}
        med = sims_limb[i].median().item()
        for j, bp in enumerate(limb_labels):
            ok += (sims_limb[i, j].item() > med) == (bp in active)
            total += 1

    return {
        "R@1": r[1], "R@5": r[5], "R@10": r[10],
        "QA@1": qa_r[1], "QA@5": qa_r[5], "QA@10": qa_r[10],
        "AR@1": ar_r[1], "AR@5": ar_r[5], "AR@10": ar_r[10],
        "Limb_acc": ok / total if total else 0.0,
        "n_queries": len(actions),
    }
