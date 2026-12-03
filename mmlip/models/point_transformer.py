"""
Point Transformer backbone shared by every stage of mmLIP.

  PointTransformerTokenEncoder  point MLP -> TransformerEncoder -> per-point tokens (B,P,D)
  PoseRegressorCrossDec         token encoder + cross-attention joint decoder (Stage 0)

Input points are (B,P,5): [x, y, z, doppler, intensity], zero-padded to P with a
boolean mask (True = valid point).
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class PointTransformerConfig:
    in_dim: int = 5
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1


class PointTransformerTokenEncoder(nn.Module):
    """Returns per-point tokens (B,P,D) without pooling, so downstream heads can attend to them."""

    def __init__(self, cfg: PointTransformerConfig):
        super().__init__()
        self.cfg = cfg

        self.point_embed = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.embed_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.num_heads,
            dim_feedforward=int(cfg.embed_dim * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.num_layers, enable_nested_tensor=False)

    def forward(self, points: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if points.ndim != 3:
            raise ValueError(f"points must be (B,P,F), got {tuple(points.shape)}")

        x = self.point_embed(points)

        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask.bool()  # PyTorch: True means "ignore"

        return self.encoder(x, src_key_padding_mask=key_padding_mask)


def load_checkpoint_file(path: str, device="cpu") -> dict:
    """torch.load that also opens older checkpoints whose metadata holds numpy scalars.

    torch>=2.6 defaults to weights_only=True, which rejects those; only fall back to
    full unpickling for files you trust.
    """
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError:
        warnings.warn(f"{path}: not loadable with weights_only=True, unpickling it fully")
        return torch.load(path, map_location=device, weights_only=False)


def load_token_encoder(encoder: PointTransformerTokenEncoder, checkpoint_path: str,
                       device="cpu") -> PointTransformerTokenEncoder:
    """Load `token_encoder.*` weights from a Stage-0 or Stage-1 checkpoint."""
    ckpt = load_checkpoint_file(checkpoint_path, device)
    state = ckpt.get("model_state_dict", ckpt)
    mapped = {k.replace("token_encoder.", "", 1): v
              for k, v in state.items() if k.startswith("token_encoder.")}
    if not mapped:
        raise ValueError(f"No token_encoder.* keys found in {checkpoint_path}")
    missing, _ = encoder.load_state_dict(mapped, strict=False)
    print(f"[token_encoder] loaded {len(mapped)} tensors from {checkpoint_path}, missing={missing}")
    return encoder


# ---------------------------------------------------------------------------
# Stage 0: pose regression head
# ---------------------------------------------------------------------------

@dataclass
class PoseRegressorCrossDecConfig:
    encoder: PointTransformerConfig
    label_dim: int = 45  # 15 joints x 3
    dec_heads: int = 4
    dec_dropout: float = 0.1


class PoseRegressorCrossDec(nn.Module):
    """
    Token encoder + cross-attention joint decoder.

    Learnable joint queries attend to the point tokens. Output is flattened as
    [x(0..J-1), y(0..J-1), z(0..J-1)] so that pred.view(B, 3, J) recovers xyz.
    """

    def __init__(self, cfg: PoseRegressorCrossDecConfig):
        super().__init__()
        if cfg.label_dim % 3 != 0:
            raise ValueError(f"label_dim must be divisible by 3, got {cfg.label_dim}")
        self.cfg = cfg
        self.joints = cfg.label_dim // 3

        self.token_encoder = PointTransformerTokenEncoder(cfg.encoder)

        d = int(cfg.encoder.embed_dim)
        self.joint_queries = nn.Parameter(torch.zeros(1, self.joints, d))
        nn.init.trunc_normal_(self.joint_queries, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=cfg.dec_heads, dropout=cfg.dec_dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dec_dropout),
            nn.Linear(d * 2, d),
        )
        self.out_norm = nn.LayerNorm(d)
        self.xyz_head = nn.Linear(d, 3)

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mem = self.token_encoder(points, mask=mask)  # (B,P,D)
        q = self.joint_queries.expand(mem.shape[0], -1, -1)  # (B,J,D)

        key_padding_mask = ~mask.bool() if mask is not None else None
        attn_out, _ = self.cross_attn(q, mem, mem, key_padding_mask=key_padding_mask,
                                      need_weights=False)
        x = q + attn_out
        x = x + self.ffn(x)
        x = self.out_norm(x)

        xyz = self.xyz_head(x)  # (B,J,3)
        return xyz.permute(0, 2, 1).reshape(xyz.shape[0], 3 * self.joints)
