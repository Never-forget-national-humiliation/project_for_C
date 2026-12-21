# -*- coding: utf-8 -*-
"""
逐频段三合一邻接矩阵构建。

A_f = α1·A_prior + α2·A_FC + α3·A_learn

- A_prior : RGNN 论文的 SEED 电极先验图（62×62，从 LibEER 的
            SEED_RGNN_ADJACENCY_MATRIX 导出，见 seed_adj_rgnn.npy）
- A_FC    : 试次内跨时间窗的皮尔逊相关，top-k 稀疏化
- A_learn : 由逐窗节点特征生成的动态图（softmax(E Eᵀ/√d)），
            按 graph_stride 降采样以控制显存

三个融合系数 α 可学习（softmax 归一化）。
"""
from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn


def _topk_sparsify(a: torch.Tensor, k: int) -> torch.Tensor:
    """a: (..., C, C)，每行只保留 top-k"""
    k = min(k, a.size(-1))
    vals, idx = a.topk(k, dim=-1)
    out = torch.zeros_like(a)
    out.scatter_(-1, idx, vals)
    return out


class TriFactorGraph(nn.Module):
    def __init__(
        self,
        n_channels: int = 62,
        n_bands: int = 5,
        d_node: int = 16,
        topk: int = 10,
        fc_topk: int | None = None,
        graph_topk: int | None = None,
        graph_stride: int = 5,
        prior_path: str | None = None,
        eps: float = 1e-8,
        mode: str = "full",
    ):
        super().__init__()
        if graph_stride < 1:
            raise ValueError("graph_stride 必须为正整数")
        if n_channels < 1 or n_bands < 1:
            raise ValueError("n_channels 和 n_bands 必须为正整数")
        self.n_channels = n_channels
        self.n_bands = n_bands
        self.fc_topk = topk if fc_topk is None else fc_topk
        self.graph_topk = topk if graph_topk is None else graph_topk
        self.stride = graph_stride
        self.eps = eps

        # ---- 先验图：保留正相关，丢弃负相关；行归一化，对角线置 1 ----
        if mode not in {"prior", "fc", "learned", "static", "full"}:
            raise ValueError(mode)
        self.mode = mode
        if mode in {"prior", "static", "full"}:
            if prior_path is None:
                prior_path = os.path.join(os.path.dirname(__file__), "..", "data", "seed_adj_rgnn.npy")
            prior = np.load(prior_path).astype(np.float32)
            # 不能用 abs：负相关边会被翻成最强正边。这里只保留正相关。
            prior = np.clip(prior, 0.0, None)
            if prior.shape != (n_channels, n_channels):
                raise ValueError(
                    f"先验图形状 {prior.shape} 与 n_channels={n_channels} 不匹配"
                )
            np.fill_diagonal(prior, 1.0)
            prior = prior / (prior.sum(axis=1, keepdims=True) + 1e-8)
            self.register_buffer("prior", torch.from_numpy(prior), persistent=True)

        # ---- 可学习部分 ----
        if mode in {"learned", "full"}:
            self.node_emb = nn.Parameter(torch.randn(n_bands, n_channels, d_node) * 0.1)
            self.feat_mlp = nn.Sequential(
                nn.Linear(1, d_node), nn.GELU(), nn.Linear(d_node, d_node)
            )
            # 温度系数：初始 exp(1.0)≈2.72，让 A_learn 不再近似均匀
            self.logit_scale = nn.Parameter(torch.tensor(1.0))

        if mode in {"static", "full"}:
            n = 2 if mode == "static" else 3
            self.alpha = nn.Parameter(torch.ones(n) / n)

    def forward(
        self,
        x_band: torch.Tensor,
        band_idx: int,
        fc: torch.Tensor | None = None,
        time_mask: torch.Tensor | None = None,
    ):
        """
        x_band: (B, T, C) 单个频段的逐窗 DE 特征
        fc    : (B, C, C) 可选，试次级功能连接（窗口级训练时由外部传入，
                避免用很短的片段估计 FC 导致噪声）
        返回：
            A_full  : (B, T, C, C)  行归一化后的最终邻接（按 stride 重复展开）
            A_learn : (B, Tg, C, C) 可学习动态图（softmax 后）
            A_logits: (B, Tg, C, C) softmax 前的未归一化 logits（ℓ2,1 正则用）
        """
        B, T, C = x_band.shape
        if C != self.n_channels:
            raise ValueError(f"通道数 {C} != n_channels={self.n_channels}")
        if not 0 <= band_idx < self.n_bands:
            raise ValueError(f"band_idx {band_idx} 超出 [0, {self.n_bands})")
        if time_mask is None:
            time_mask = torch.ones(B, T, dtype=torch.bool, device=x_band.device)
        if time_mask.shape != (B, T):
            raise ValueError(f"time_mask shape {tuple(time_mask.shape)} != {(B, T)}")
        if fc is not None and fc.shape != (B, C, C):
            raise ValueError(f"fc shape {tuple(fc.shape)} != {(B, C, C)}")
        valid = time_mask.to(dtype=x_band.dtype)

        # ---- A_FC：优先用外部传入的试次级 FC ----
        if self.mode in {"fc", "static", "full"} and fc is None:
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (x_band * valid.unsqueeze(-1)).sum(dim=1) / denom
            xc = (x_band - mean.unsqueeze(1)) * valid.unsqueeze(-1)
            denom_cov = (denom - 1.0).clamp_min(1.0)
            cov = torch.bmm(xc.transpose(1, 2), xc) / denom_cov.view(B, 1, 1)
            var = (xc * xc).sum(dim=1) / denom_cov
            std = var.clamp_min(0.0).sqrt() + self.eps
            fc = cov / (std.unsqueeze(2) * std.unsqueeze(1))
            fc = torch.relu(fc)
            if self.fc_topk > 0:
                fc = _topk_sparsify(fc, self.fc_topk)
        if self.mode in {"fc", "static", "full"}:
            mass = fc.sum(dim=-1, keepdim=True)
            fc = torch.where(mass > self.eps, fc / mass.clamp_min(self.eps),
                             torch.eye(C, device=fc.device, dtype=fc.dtype))

        # ---- A_learn：逐窗动态图（按 stride 降采样）----
        xs = x_band[:, :: self.stride, :]                        # (B, Tg, C)
        graph_mask = time_mask[:, :: self.stride]
        parts = []
        if self.mode in {"prior", "static", "full"}:
            parts.append(self.prior.view(1, 1, C, C))
        if self.mode in {"fc", "static", "full"}:
            parts.append(fc.unsqueeze(1))
        if self.mode in {"learned", "full"}:
            e = self.node_emb[band_idx].view(1, 1, C, -1) + self.feat_mlp(xs.unsqueeze(-1))
            scores_logits = torch.einsum("btid,btjd->btij", e, e) / (e.size(-1) ** 0.5)
            # 温度缩放：让可学习图变尖锐
            scores = scores_logits * torch.exp(self.logit_scale)
            if self.graph_topk > 0:
                k = min(self.graph_topk, C)
                vals, idx = scores.topk(k, dim=-1)
                sparse = torch.full_like(scores, float("-inf"))
                sparse.scatter_(-1, idx, vals)
                scores = sparse
            a_learn = torch.softmax(scores, dim=-1)                    # (B, Tg, C, C)
            a_learn = a_learn * graph_mask[:, :, None, None].to(a_learn.dtype)

            # ---- 融合 ----
            parts.append(a_learn)
        else:
            a_learn = x_band.new_zeros((B, xs.size(1), C, C))
            scores_logits = a_learn
        if len(parts) == 1:
            a = parts[0]
        else:
            alpha = torch.softmax(self.alpha, dim=0)
            a = sum(w * part for w, part in zip(alpha, parts))
        a = a / (a.sum(dim=-1, keepdim=True) + self.eps)

        # 按 stride 展开回 T 个时间窗
        if a.size(1) == 1:
            a_full = a.expand(B, T, C, C)
        elif a.size(1) != T:
            a_full = a.repeat_interleave(self.stride, dim=1)[:, :T]
        else:
            a_full = a
        a_full = a_full * time_mask[:, :, None, None].to(a_full.dtype)
        return a_full, a_learn, scores_logits, graph_mask

