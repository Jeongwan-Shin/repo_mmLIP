"""Contrastive losses used by mmLIP."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def contrastive_loss(emb_a, emb_b, logit_scale, neg_mask: Optional[torch.Tensor] = None):
    """Symmetric InfoNCE between two (B,D) L2-normed embedding sets.

    neg_mask (B,B): False marks an off-diagonal pair that must not be used as a
    negative (e.g. two samples of the same action). Returns (loss, a->b top-1 acc).
    """
    logits = logit_scale * emb_a @ emb_b.T
    B = logits.shape[0]
    labels = torch.arange(B, device=logits.device)
    if neg_mask is not None:
        valid = neg_mask.to(logits.device) | torch.eye(B, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(~valid, float("-inf"))
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    acc = (logits.argmax(1) == labels).float().mean()
    return loss, acc


def point_confidence_loss(point_emb, text_cls, point_mask, logit_scale, alpha, conf_temp=1.0):
    """Point Confidence Loss: point-level InfoNCE with confidence-weighted points.

    point_emb  (B,P,D) L2-normed per-point projections
    text_cls   (B,D)   L2-normed text CLS embeddings
    point_mask (B,P)   True for valid points
    alpha      curriculum factor (1 = uniform weights, 0 = fully confidence-weighted)

    For point i of sample b:
      S[b,i,j] = logit_scale * <point_emb[b,i], text_cls[j]>        (j over the batch)
      w[b,i]   = alpha + (1 - alpha) * sigmoid(max_j cos[b,i,j] / conf_temp)   (stop-grad)
    and the per-point cross-entropy toward text b is averaged with weights mask * w.
    Returns (loss, mean confidence over valid points).
    """
    B, P, _ = point_emb.shape
    cos = torch.einsum("bpd,jd->bpj", point_emb, text_cls)  # (B,P,B)

    conf = torch.sigmoid(cos.max(dim=-1).values / conf_temp).detach()  # (B,P)
    w = alpha + (1.0 - alpha) * conf

    targets = torch.arange(B, device=point_emb.device).view(B, 1).expand(B, P)
    ce = F.cross_entropy((logit_scale * cos).reshape(B * P, B), targets.reshape(B * P),
                         reduction="none").view(B, P)

    valid = point_mask.float()
    weight = valid * w
    loss = (ce * weight).sum() / weight.sum().clamp(min=1.0)
    mean_conf = (conf * valid).sum() / valid.sum().clamp(min=1.0)
    return loss, mean_conf
