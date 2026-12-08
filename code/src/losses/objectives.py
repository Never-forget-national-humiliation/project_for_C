# -*- coding: utf-8 -*-
"""损失函数：SupCon、类原型对齐、图正则。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """有监督对比损失（Khosla et al., 2020 的简化实现）。"""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.t = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # features: (B,d) 已 L2 归一化；labels: (B,)
        sim = features @ features.t() / self.t
        b = features.size(0)
        mask = torch.eye(b, dtype=torch.bool, device=features.device)
        pos = (labels.view(-1, 1) == labels.view(1, -1)) & (~mask)

        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp = torch.exp(sim) * (~mask)
        log_prob = sim - torch.log(exp.sum(dim=1, keepdim=True) + 1e-12)
        pos_cnt = pos.sum(dim=1)
        valid = pos_cnt > 0
        if valid.sum() == 0:
            return features.sum() * 0.0
        loss = -(log_prob * pos).sum(dim=1)[valid] / pos_cnt[valid]
        return loss.mean()


class PrototypeLoss(nn.Module):
    """EMA 类原型对齐：每个样本向其类原型靠拢（余弦相似度）。

    无对抗、无需目标域数据，训练稳定。
    """

    def __init__(self, num_classes: int, dim: int, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor):
        f = F.normalize(features.detach(), dim=-1)
        for c in labels.unique():
            ci = int(c)
            m = labels == c
            mean = f[m].mean(dim=0)
            if not bool(self.initialized[ci]):
                self.prototypes[ci] = mean
                self.initialized[ci] = True
            else:
                self.prototypes[ci] = (
                    self.momentum * self.prototypes[ci] + (1 - self.momentum) * mean
                )

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        f = F.normalize(features, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        cos = (f * p[labels]).sum(dim=-1)          # (B,)
        mask = self.initialized[labels]
        if mask.sum() == 0:
            return features.sum() * 0.0
        return (1.0 - cos[mask]).mean()


def graph_sparsity_l21(a_logits: torch.Tensor) -> torch.Tensor:
    """ℓ2,1 稀疏正则：作用在 softmax 前的未归一化 logits 上。

    注意：不要作用在 softmax 后的概率行上，否则会奖励均匀分布，与稀疏目标相反。
    """
    return a_logits.pow(2).sum(dim=-1).sqrt().mean()


def graph_temporal_smoothness(a_learn: torch.Tensor) -> torch.Tensor:
    """拓扑变化速率：相邻时间窗图的 Frobenius 距离平方"""
    if a_learn.size(1) < 2:
        return a_learn.sum() * 0.0
    diff = a_learn[:, 1:] - a_learn[:, :-1]
    return diff.pow(2).mean()

