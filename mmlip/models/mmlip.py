"""
mmLIP: token-level radar-text alignment with Point Confidence Loss (PCL).

Radar point tokens from the Point Transformer are aligned to a frozen CLIP text
encoder through three contrastive objectives:

  L_cross  cross-modal attention (Q = point tokens, K/V = CLIP text tokens) -> pooled embedding
  L_stand  standalone mean-pool of point tokens (the radar-only embedding used at inference)
  L_pcl    point-level InfoNCE, each point weighted by its confidence

  L = (1 - a - g) * L_cross + a * L_stand + g * L_pcl     (a = aux_weight, g = pcl_weight)

Point confidence. For point i of sample b, m_{b,i} = max_j cos(point_i, text_cls_j)
over the batch texts. Points that match no text in the batch are likely clutter.
The weight is w_{b,i} = alpha + (1 - alpha) * sigmoid(m_{b,i} / conf_temp), with a
curriculum alpha = max(0, 1 - epoch / warmup_epochs): uniform weighting at epoch 0,
fully confidence-weighted after the warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import contrastive_loss, point_confidence_loss
from .point_transformer import PointTransformerConfig, PointTransformerTokenEncoder, load_checkpoint_file

CLIP_TEXT_DIM = 512  # hidden size of the CLIP ViT-B/32 text transformer


class CrossModalAttention(nn.Module):
    """Q = point tokens, K/V = text tokens -> masked mean-pool -> embedding."""

    def __init__(self, point_dim, other_dim, proj_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.kv_proj = nn.Linear(other_dim, point_dim)
        self.cross_attn = nn.MultiheadAttention(
            point_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(point_dim)
        self.ffn = nn.Sequential(
            nn.Linear(point_dim, point_dim * 2), nn.GELU(),
            nn.Linear(point_dim * 2, point_dim))
        self.norm2 = nn.LayerNorm(point_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(point_dim, proj_dim), nn.GELU(),
            nn.Linear(proj_dim, proj_dim))

    def forward(self, point_tokens, other_tokens, point_mask=None):
        kv = self.kv_proj(other_tokens)
        attn_out, _ = self.cross_attn(point_tokens, kv, kv, need_weights=False)
        x = self.norm1(point_tokens + attn_out)
        x = self.norm2(x + self.ffn(x))
        return F.normalize(self.out_proj(masked_mean(x, point_mask)), dim=-1)


class StandalonePool(nn.Module):
    """Masked mean-pool of point tokens -> embedding. Needs no text at inference."""

    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim), nn.GELU(),
            nn.Linear(proj_dim, proj_dim))

    def forward(self, tokens, mask=None):
        return F.normalize(self.proj(masked_mean(tokens, mask)), dim=-1)


class PointProjection(nn.Module):
    """Per-point projection (B,P,D) -> (B,P,proj_dim), L2-normalized, for L_pcl."""

    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim), nn.GELU(),
            nn.Linear(proj_dim, proj_dim))

    def forward(self, tokens):
        return F.normalize(self.proj(tokens), dim=-1)


def masked_mean(x, mask=None):
    if mask is None:
        return x.mean(dim=1)
    w = mask.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1)


@dataclass
class MMLIPConfig:
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    proj_dim: int = 512
    cross_heads: int = 4
    clip_model_name: str = "openai/clip-vit-base-patch32"
    aux_weight: float = 0.4         # a: weight of L_stand
    pcl_weight: float = 0.3         # g: weight of L_pcl
    warmup_epochs: int = 30         # PCL curriculum length
    conf_temp: float = 1.0
    init_logit_scale: float = float(np.log(1 / 0.07))


class MMLIP(nn.Module):
    def __init__(self, cfg: MMLIPConfig):
        super().__init__()
        self.cfg = cfg

        self.token_encoder = PointTransformerTokenEncoder(PointTransformerConfig(
            in_dim=5, embed_dim=cfg.embed_dim, num_layers=cfg.num_layers,
            num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout))

        self.cross_attn = CrossModalAttention(
            cfg.embed_dim, CLIP_TEXT_DIM, cfg.proj_dim, cfg.cross_heads, cfg.dropout)
        self.standalone_pool = StandalonePool(cfg.embed_dim, cfg.proj_dim)
        self.point_proj = PointProjection(cfg.embed_dim, cfg.proj_dim)

        from transformers import CLIPModel, CLIPTokenizer
        self.tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(cfg.clip_model_name, torch_dtype=torch.float32)
        for p in self.clip_model.parameters():
            p.requires_grad = False
        self.clip_model.eval()

        self.logit_scale = nn.Parameter(torch.tensor(float(cfg.init_logit_scale)))
        self.register_buffer("current_epoch", torch.tensor(0, dtype=torch.long))

    # -- training-state helpers ---------------------------------------------

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip_model.eval()  # CLIP stays frozen, including dropout
        return self

    def set_epoch(self, epoch: int):
        self.current_epoch.fill_(int(epoch))

    def get_alpha(self) -> float:
        we = max(1, self.cfg.warmup_epochs)
        return max(0.0, 1.0 - float(self.current_epoch.item()) / we)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """State dict without the frozen CLIP weights (they are re-downloaded from HF)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("clip_model.")}

    @classmethod
    def from_pretrained(cls, repo_id: str = "jeongwanshin/mmLIP", device="cpu") -> "MMLIP":
        """Build mmLIP from a Hugging Face Hub repo holding config.json + model.safetensors."""
        import json
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo_id, "config.json")) as f:
            model = cls(MMLIPConfig(**json.load(f)))
        model.load_checkpoint(hf_hub_download(repo_id, "model.safetensors"), device=device)
        return model

    def load_checkpoint(self, path: str, device="cpu"):
        """Load an mmLIP checkpoint (.pt or .safetensors), with or without the frozen CLIP weights inside."""
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            ckpt = load_file(str(path), device=str(device))
        else:
            ckpt = load_checkpoint_file(path, device)
        state = ckpt.get("model_state_dict", ckpt)
        state = {k: v for k, v in state.items() if not k.startswith("clip_model.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("clip_model.")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return ckpt

    # -- encoders -----------------------------------------------------------

    def encode_point_tokens(self, points, mask):
        return self.token_encoder(points, mask=mask)

    @torch.no_grad()
    def encode_text(self, texts: List[str], device):
        """Frozen CLIP text encoder -> (token states (B,L,512), L2-normed CLS (B,512))."""
        tok = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=77, return_tensors="pt").to(device)
        out = self.clip_model.text_model(
            input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        text_cls = self.clip_model.text_projection(out.pooler_output)
        return out.last_hidden_state, F.normalize(text_cls, dim=-1)

    def encode_points(self, points, mask):
        """Radar-only embedding (B, proj_dim) used for retrieval and zero-shot recognition."""
        return self.standalone_pool(self.encode_point_tokens(points, mask), mask)

    def encode_text_cls(self, texts: List[str], device):
        return self.encode_text(texts, device)[1]

    # -- training -----------------------------------------------------------

    def forward(self, points, mask, texts: List[str],
                neg_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Compute the mmLIP loss for a batch of (point cloud, text) pairs.

        neg_mask (B,B) marks which off-diagonal pairs are valid negatives; pairs
        that share an action (QA / ActionRec) or a moving limb (QA-LimbFocus)
        are excluded. None means all pairs are negatives.
        """
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        point_tokens = self.encode_point_tokens(points, mask)
        text_tokens, text_cls = self.encode_text(texts, points.device)

        cross_emb = self.cross_attn(point_tokens, text_tokens, mask)
        loss_cross, _ = contrastive_loss(cross_emb, text_cls, logit_scale, neg_mask)

        stand_emb = self.standalone_pool(point_tokens, mask)
        loss_stand, acc = contrastive_loss(stand_emb, text_cls, logit_scale, neg_mask)

        alpha = self.get_alpha()
        loss_pcl, mean_conf = point_confidence_loss(
            self.point_proj(point_tokens), text_cls, mask, logit_scale, alpha,
            conf_temp=self.cfg.conf_temp)

        a, g = self.cfg.aux_weight, self.cfg.pcl_weight
        loss = (1.0 - a - g) * loss_cross + a * loss_stand + g * loss_pcl

        return {
            "loss": loss,
            "cross": loss_cross.detach(),
            "stand": loss_stand.detach(),
            "pcl": loss_pcl.detach(),
            "alpha": torch.tensor(alpha),
            "conf": mean_conf.detach(),
            "acc": acc.detach(),
        }
