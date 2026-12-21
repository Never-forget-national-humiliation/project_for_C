# -*- coding: utf-8 -*-
"""图卷积层、频段共享时间 Transformer、跨频段门控融合。"""
from __future__ import annotations

import torch
import torch.nn as nn


class GCNLayer(nn.Module):
    """H' = A · (H W)，带残差与 LayerNorm。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # h: (B,T,C,d_in)  a: (B,T,C,C)
        msg = torch.einsum("btij,btjd->btid", a, h)
        out = self.drop(self.act(self.lin(msg)))
        out = self.norm(out + self.res(h))
        return out


class TemporalEncoder(nn.Module):
    """EEG-Conformer 式时间编码器：线性投影 + 位置编码 + Transformer。

    所有频段共享同一个实例（这是"轻量"卖点的来源）。
    """

    def __init__(self, in_dim: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h: torch.Tensor,
        time_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # h: (B,T,d_in)
        t = h.size(1)
        if t > self.pos.size(1):
            raise ValueError(f"时间长度 {t} 超过位置编码上限 {self.pos.size(1)}")
        z = self.proj(h) + self.pos[:, :t]
        key_padding_mask = None if time_mask is None else ~time_mask.bool()
        if key_padding_mask is not None:
            # PyTorch attention has no valid key for a fully padded query row and
            # can produce NaNs there. Replace those rows after the encoder as well
            # as before it so masked pooling never sees NaNs.
            valid = ~key_padding_mask
            z = z.masked_fill(~valid.unsqueeze(-1), 0.0)
        z = self.encoder(z, src_key_padding_mask=key_padding_mask)
        if key_padding_mask is not None:
            z = z.masked_fill(~valid.unsqueeze(-1), 0.0)
        return self.norm(z)


class BandFusion(nn.Module):
    """跨频段门控融合：g = softmax(Linear(z_f))，z = Σ g_f · z_f。"""

    def __init__(self, d_model: int, mode: str = "gate"):
        super().__init__()
        if mode not in {"gate", "mean"}:
            raise ValueError("band fusion mode must be 'gate' or 'mean'")
        self.mode = mode
        self.score = nn.Linear(d_model, 1)
        if mode == "mean":
            self.score.requires_grad_(False)

    def forward(self, z: torch.Tensor):
        # z: (B,F,d)
        if self.mode == "mean":
            g = torch.full(
                (z.size(0), z.size(1)), 1.0 / z.size(1),
                device=z.device, dtype=z.dtype,
            )
        else:
            s = self.score(z).squeeze(-1)      # (B,F)
            g = torch.softmax(s, dim=-1)
        fused = (g.unsqueeze(-1) * z).sum(dim=1)
        return fused, g

