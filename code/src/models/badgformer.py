# -*- coding: utf-8 -*-
"""BADG-Former 主模型：逐频段三合一动态图 + 2 层 GCN + 频段共享 Transformer + 门控融合。"""
from __future__ import annotations

import torch
import torch.nn as nn

from .graph_builder import TriFactorGraph
from .layers import GCNLayer, TemporalEncoder, BandFusion


class BADGFormer(nn.Module):
    def __init__(
        self,
        n_channels: int = 62,
        n_bands: int = 5,
        num_classes: int = 3,
        d_node: int = 16,
        gcn_hidden: int = 32,
        gcn_layers: int = 2,
        d_model: int = 64,
        nhead: int = 4,
        t_layers: int = 2,
        dropout: float = 0.2,
        topk: int = 10,
        fc_topk: int | None = None,
        graph_topk: int | None = None,
        graph_stride: int = 5,
        prior_path: str | None = None,
        use_graph: bool = True,
        band_fusion: str = "gate",
        graph_mode: str = "full",
    ):
        super().__init__()
        self.n_bands = n_bands
        self.use_graph = use_graph
        self.graph_stride = graph_stride
        self.graphs = None
        if use_graph:
            # Keep common layers identically initialized across graph ablations.
            with torch.random.fork_rng(devices=[]):
                self.graphs = TriFactorGraph(
                    n_channels=n_channels, n_bands=n_bands, d_node=d_node,
                    topk=topk, fc_topk=fc_topk, graph_topk=graph_topk,
                    graph_stride=graph_stride, prior_path=prior_path, mode=graph_mode,
                )
        self.gcn_layers = gcn_layers
        self.gcn_hidden = gcn_hidden
        self.gcns = nn.ModuleList()
        for _ in range(n_bands):
            layers = nn.ModuleList()
            dim = 1                     # 每个频段都从 1 维输入开始（不能跨频段复用）
            for _l in range(gcn_layers):
                layers.append(GCNLayer(dim, gcn_hidden, dropout=dropout))
                dim = gcn_hidden
            self.gcns.append(layers)

        # 频段共享的时间编码器（轻量卖点）
        # 输入不再对通道取均值，而是保留 62 个电极的 GCN 输出后线性投影，
        # 避免图分支对时间路径近似恒等。
        self.node_proj = nn.Linear(n_channels * gcn_hidden, d_model)
        self.temporal = TemporalEncoder(
            in_dim=d_model, d_model=d_model, nhead=nhead,
            num_layers=t_layers, dropout=dropout,
        )
        self.fusion = BandFusion(d_model, mode=band_fusion)

        # 线性旁路：时间平均 DE -> 线性 -> 加到融合表示
        # 作用：保证模型至少不劣于"均值特征 + 线性分类"的强基线
        self.skip_proj = nn.Sequential(
            nn.LayerNorm(n_channels * n_bands),
            nn.Linear(n_channels * n_bands, d_model),
        )

        # 展平通道分支：GCN 输出不做通道平均，直接展平后投影
        # 作用：保留空间模式（DGCNN 正是靠这一点强于均值池化）
        self.flat_proj = nn.Sequential(
            nn.LayerNorm(n_channels * gcn_hidden),
            nn.Linear(n_channels * gcn_hidden, d_model),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_model, num_classes)
        )

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        weights = mask.to(dtype=x.dtype)
        while weights.ndim < x.ndim:
            weights = weights.unsqueeze(-1)
        total = weights.sum(dim=dim).clamp_min(1.0)
        return (x * weights).sum(dim=dim) / total

    def forward(
        self,
        x: torch.Tensor,
        fc: torch.Tensor | None = None,
        time_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        """
        x : (B, T, C, F)
        fc: (B, F, C, C) 可选，试次级功能连接（窗口级训练时用）
        """
        b, t, c, f = x.shape
        if fc is not None and fc.shape != (b, f, c, c):
            raise ValueError(f"fc shape {tuple(fc.shape)} != {(b, f, c, c)}")
        if time_mask is None:
            time_mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
        if time_mask.shape != (b, t):
            raise ValueError(f"time_mask shape {tuple(time_mask.shape)} != {(b, t)}")
        if not bool(time_mask.any(dim=1).all()):
            raise ValueError("每个样本至少需要一个有效时间窗。")

        zs, a_learns, a_logits_list, graph_masks, flats = [], [], [], [], []
        for bi in range(f):
            fc_b = fc[:, bi] if fc is not None else None
            if self.use_graph:
                a_full, a_learn, a_logits, graph_mask = self.graphs(
                    x[..., bi], bi, fc=fc_b, time_mask=time_mask
                )
            else:
                a_full = torch.eye(c, device=x.device, dtype=x.dtype).view(1, 1, c, c)
                a_full = a_full.expand(b, t, c, c)
                a_full = a_full * time_mask[:, :, None, None].to(a_full.dtype)
                tg = (t + self.graph_stride - 1) // self.graph_stride
                # Keep the same graph-time validity convention as the graph path.
                # The no-graph branch still returns a mask so downstream diagnostics
                # and loss code can handle both configurations uniformly.
                graph_mask = time_mask[:, ::self.graph_stride]
                a_learn = x.new_zeros((b, tg, c, c))
                a_logits = x.new_zeros((b, tg, c, c))
            h = x[..., bi].unsqueeze(-1)          # (B,T,C,1)
            for layer in self.gcns[bi]:
                h = layer(h, a_full)              # (B,T,C,d)
                h = h * time_mask[:, :, None, None].to(h.dtype)
            # 展平通道分支：先在时间维平均，再展平所有通道
            flats.append(self._masked_mean(h, time_mask, dim=1).reshape(b, -1))
            # 时间分支保留通道维，不再对 62 个电极取均值
            h_flat = h.reshape(b, t, c * self.gcn_hidden)
            z_seq = self.temporal(self.node_proj(h_flat), time_mask=time_mask)
            z = self._masked_mean(z_seq, time_mask, dim=1)
            zs.append(z)
            a_learns.append(a_learn)
            a_logits_list.append(a_logits)
            graph_masks.append(graph_mask)

        z = torch.stack(zs, dim=1)                # (B,F,d_model)
        fused, gates = self.fusion(z)

        # 线性旁路 + 展平通道分支
        skip = self._masked_mean(x, time_mask, dim=1).reshape(b, -1)
        flat = torch.stack(flats, dim=0).mean(dim=0)   # (B, C*d)，跨频段平均
        fused = fused + self.skip_proj(skip) + self.flat_proj(flat)

        logits = self.classifier(fused)

        if return_aux:
            return logits, {
                "band_gates": gates,
                "a_learn": a_learns,
                "a_logits": a_logits_list,
                "graph_masks": graph_masks,
                "time_mask": time_mask,
                "features": fused,
            }
        return logits

