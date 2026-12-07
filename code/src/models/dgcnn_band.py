# -*- coding: utf-8 -*-
"""
逐频段 DGCNN 骨架。

移植自 LibEER 的 DGCNN 实现（MIT License），并扩展为：
- 每个频段拥有独立的可学习邻接矩阵
- 各频段分别做 Chebyshev 图卷积，最后拼接所有电极/频段特征
- 输入兼容 (B, T, C, F)：T>1 时对时间取平均（窗口级训练时 T=1）

引用：T. Song et al., "EEG Emotion Recognition Using Dynamical Graph
Convolutional Neural Networks", IEEE TAFFC, 2020.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def laplacian(w: torch.Tensor) -> torch.Tensor:
    d = torch.sum(w, dim=-1)
    d_re = 1.0 / torch.sqrt(d + 1e-5)
    d_matrix = torch.diag_embed(d_re)
    return torch.eye(d_matrix.shape[-1], device=w.device) - torch.matmul(
        torch.matmul(d_matrix, w), d_matrix)


class GraphConv(nn.Module):
    """Chebyshev 图卷积（k 阶）。"""

    def __init__(self, k: int, in_channels: int, out_channels: int):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(k * in_channels, out_channels))
        nn.init.xavier_uniform_(self.weight)

    def chebyshev(self, x: torch.Tensor, lap: torch.Tensor) -> torch.Tensor:
        if self.k == 1:
            return x.unsqueeze(1)
        if self.k == 2:
            return torch.cat((x.unsqueeze(1), torch.matmul(lap, x).unsqueeze(1)), dim=1)
        t0, t1 = x, torch.matmul(lap, x)
        t = torch.cat((t0.unsqueeze(1), t1.unsqueeze(1)), dim=1)
        for _ in range(2, self.k):
            t0, t1 = t1, 2 * torch.matmul(lap, t1) - t0
            t = torch.cat((t, t1.unsqueeze(1)), dim=1)
        return t

    def forward(self, x: torch.Tensor, lap: torch.Tensor) -> torch.Tensor:
        cp = self.chebyshev(x, lap)              # (B, k, C, F)
        cp = cp.permute(0, 2, 3, 1).flatten(2)   # (B, C, F*k)
        return torch.matmul(cp, self.weight)


class B1ReLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        return torch.relu(self.bias + x)


class DGCNNBand(nn.Module):
    def __init__(self, num_electrodes: int = 62, n_bands: int = 5,
                 num_classes: int = 3, k: int = 2, hidden: int = 64,
                 dropout: float = 0.5):
        super().__init__()
        self.C, self.F = num_electrodes, n_bands
        self.adj = nn.Parameter(torch.empty(n_bands, num_electrodes, num_electrodes))
        self.adj_bias = nn.Parameter(torch.empty(n_bands, 1, 1))
        nn.init.xavier_uniform_(self.adj)
        nn.init.trunc_normal_(self.adj_bias, mean=0.0, std=0.1)

        # 每个频段独立邻接，但节点特征仍用全部 F 个频段
        # （保留跨频段信息，避免早期就把频段割裂）
        self.convs = nn.ModuleList([GraphConv(k, n_bands, hidden) for _ in range(n_bands)])
        self.act = B1ReLU(hidden)
        self.drop = nn.Dropout(dropout)

        # 跨频段门控融合：避免直接拼接导致 FC 参数爆炸（5M -> ~1M）
        self.band_score = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1)
        )
        self.fc = nn.Linear(num_electrodes * hidden, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor, fc: torch.Tensor | None = None,
                return_aux: bool = False):
        # x: (B, T, C, F)；T>1 时先对时间平均（窗口级 T=1）
        if x.dim() == 4:
            x = x.mean(dim=1)                     # (B, C, F)
        b, c, f = x.shape

        outs = []
        for bi in range(f):
            adj = torch.relu(self.adj[bi] + self.adj_bias[bi])   # (C,C)
            lap = laplacian(adj)
            h = self.convs[bi](x, lap)            # (B, C, F) -> (B, C, hidden)
            h = self.drop(self.act(h))
            outs.append(h)

        h_all = torch.stack(outs, dim=1)           # (B, F, C, hidden)
        # 门控：先在各电极上平均得到每个频段的向量 (B,F,hidden)，再打分
        score = self.band_score(h_all.mean(dim=2)).squeeze(-1)   # (B, F)
        gates = torch.softmax(score, dim=-1)
        h_fused = (gates[..., None, None] * h_all).sum(dim=1)         # (B, C, hidden)

        z = h_fused.flatten(1)                     # (B, C*hidden)
        z = self.drop(z)
        z = self.fc(z)
        z = self.drop(z)
        logits = self.fc2(z)

        if return_aux:
            # 与 BADGFormer 的接口对齐；本骨架没有门控/可学习图，返回占位
            return logits, {
                "band_gates": gates,
                "features": z,
                "a_learn": [],
            }
        return logits

