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


def graph_sparsity_l21(a: torch.Tensor) -> torch.Tensor:
    """ℓ2,1 范数（行 ℓ2 的均值）。

    **保留仅为复现 codex 方案与做对照，本身不是稀疏正则。**

    数学事实（C=62，行和为 1 的概率单纯形上）：

    - 均匀行 ||a_i||_2 = 1/√62 ≈ 0.127，one-hot 行 = 1.000
    - 所以"最小化"ℓ2,1 会把概率行推向**均匀**，与稀疏相反；
    - 若作用在 logits 上，最小化同样把所有 logits 压到 0，
      softmax 之后依然是均匀分布；
    - 若已有硬 top-k 掩码，支撑集大小由 k 固定，ℓ2,1 无法再改变稀疏度，
      只会缩小 logit 尺度，并被可学习的 ``logit_scale`` 反向抵消（退化）。

    稀疏惩罚请用 :func:`graph_entropy` 或 :func:`graph_topk_tail_mass`，
    见 :func:`graph_sparsity_penalty`。
    """
    return a.pow(2).sum(dim=-1).sqrt().mean()


def graph_entropy(a_prob: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """行熵（nats，按行取均值）。**最小化**它才使每行变尖。"""
    p = a_prob.clamp_min(eps)
    return -(p * p.log()).sum(dim=-1).mean()


def graph_topk_tail_mass(a_prob: torch.Tensor, k: int = 10) -> torch.Tensor:
    """top-k 之外的"尾部质量"，即 1 - Σ_{j∈topk} a_ij 的行均值。

    最小化它 = 把概率质量集中到 k 条边上：既保证支撑集恰好是 k
    （不会像熵最小化那样塌缩成单一 hub），又能给出可读的稀疏度数字。
    值域 [0, 1-1/k]。
    """
    k = min(int(k), a_prob.size(-1))
    vals, _ = a_prob.topk(k, dim=-1)
    return (1.0 - vals.sum(dim=-1)).mean()


def _valid_graph_rows(
    items: list[torch.Tensor],
    masks: list[torch.Tensor] | None,
) -> list[torch.Tensor]:
    if masks is None:
        return items
    if len(items) != len(masks):
        raise ValueError(f"graph items count {len(items)} != mask count {len(masks)}")
    valid_items = []
    for item, mask in zip(items, masks):
        if item.numel() == 0:
            continue
        if mask.shape[:2] != item.shape[:2]:
            raise ValueError(
                f"graph mask shape {tuple(mask.shape)} does not match "
                f"graph shape {tuple(item.shape)}"
            )
        valid = mask.bool().reshape(-1)
        flat = item.reshape(-1, item.shape[-2], item.shape[-1])
        if bool(valid.any()):
            valid_items.append(flat[valid])
    return valid_items


def graph_sparsity_penalty(
    mode: str,
    a_logits: list[torch.Tensor] | None,
    a_learn: list[torch.Tensor] | None,
    k: int = 10,
    masks: list[torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """统一的稀疏惩罚入口，跨频段取平均。

    mode:
        ``l21_logits`` : codex 方案（基线，不稀疏，仅用于对照）
        ``l21_probs``  : ℓ2,1 作用在 softmax 概率上（同样不稀疏，对照）
        ``entropy``    : 行熵最小化
        ``topk_tail``  : top-k 尾部质量最小化（推荐）
    """
    if mode == "l21_logits":
        items = a_logits or []
        fn = graph_sparsity_l21
    elif mode == "l21_probs":
        items = a_learn or []
        fn = graph_sparsity_l21
    elif mode == "entropy":
        items = a_learn or []
        fn = graph_entropy
    elif mode == "topk_tail":
        items = a_learn or []
        fn = lambda a: graph_topk_tail_mass(a, k=k)  # noqa: E731
    else:
        raise ValueError(f"未知 sparse mode: {mode}")
    if masks is None:
        items = [a for a in items if a.numel() > 0]
    else:
        items = _valid_graph_rows(items, masks)
    if not items:
        if a_learn:
            return a_learn[0].sum() * 0.0
        if a_logits:
            return a_logits[0].sum() * 0.0
        return None
    return sum(fn(a) for a in items) / len(items)


def graph_temporal_smoothness(
    a_learn: torch.Tensor,
    graph_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """拓扑变化速率：相邻时间窗图的 Frobenius 距离平方"""
    if a_learn.size(1) < 2:
        return a_learn.sum() * 0.0
    diff = a_learn[:, 1:] - a_learn[:, :-1]
    if graph_mask is None:
        return diff.pow(2).mean()
    valid_pair = graph_mask[:, 1:].bool() & graph_mask[:, :-1].bool()
    if not bool(valid_pair.any()):
        return diff.sum() * 0.0
    weights = valid_pair[:, :, None, None].to(diff.dtype)
    elements_per_pair = diff.shape[-2] * diff.shape[-1]
    return (diff.pow(2) * weights).sum() / (
        weights.sum().clamp_min(1.0) * elements_per_pair
    )

