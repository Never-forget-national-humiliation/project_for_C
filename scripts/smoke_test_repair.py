# -*- coding: utf-8 -*-
"""BADG-Former 修复版的最小模型冒烟测试。

该脚本只验证张量形状、padding mask、图正则输入和 no-graph 分支，
不产生论文结果。请在 AutoDL 的 PyTorch 环境中运行。

用法::

    PYTHONPATH=code python scripts/smoke_test_repair.py
    PYTHONPATH=code python scripts/smoke_test_repair.py --device cuda
"""
from __future__ import annotations

import argparse
import tempfile

import numpy as np
import torch

from src.losses.objectives import graph_sparsity_penalty, graph_temporal_smoothness
from src.models.badgformer import BADGFormer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(2024)

    b, t, c, f = 2, 7, 4, 2
    x = torch.randn(b, t, c, f, device=device)
    mask = torch.tensor(
        [[True, True, True, True, True, True, True],
         [True, True, True, True, False, False, False]],
        dtype=torch.bool, device=device,
    )

    with tempfile.TemporaryDirectory() as tmp:
        prior_path = f"{tmp}/prior.npy"
        np.save(prior_path, np.eye(c, dtype=np.float32))
        model = BADGFormer(
            n_channels=c, n_bands=f, num_classes=3,
            d_model=8, nhead=2, t_layers=1, gcn_hidden=4,
            graph_stride=3, fc_topk=2, graph_topk=2,
            dropout=0.0, prior_path=prior_path,
        ).to(device).eval()

        with torch.no_grad():
            logits, aux = model(x, time_mask=mask, return_aux=True)
            x_changed = x.clone()
            x_changed[1, 4:] = 1e6
            logits_changed = model(x_changed, time_mask=mask)

        if logits.shape != (b, 3) or not torch.isfinite(logits).all():
            raise AssertionError(f"unexpected logits {tuple(logits.shape)}")
        if not torch.allclose(logits[1], logits_changed[1], atol=1e-5, rtol=1e-5):
            raise AssertionError("masked padding changed the model output")
        expected_tg = (t + 3 - 1) // 3
        for a, m in zip(aux["a_learn"], aux["graph_masks"]):
            if a.shape[:2] != (b, expected_tg) or m.shape != (b, expected_tg):
                raise AssertionError(f"graph shape mismatch {a.shape} / {m.shape}")
            if not torch.isfinite(a).all():
                raise AssertionError("non-finite learned graph")
        sparse = graph_sparsity_penalty(
            "entropy", aux["a_logits"], aux["a_learn"],
            masks=aux["graph_masks"],
        )
        temporal = graph_temporal_smoothness(aux["a_learn"][0], aux["graph_masks"][0])
        if not torch.isfinite(sparse) or not torch.isfinite(temporal):
            raise AssertionError("non-finite graph regularizer")

        no_graph = BADGFormer(
            n_channels=c, n_bands=f, num_classes=3,
            d_model=8, nhead=2, t_layers=1, gcn_hidden=4,
            graph_stride=3, dropout=0.0, use_graph=False,
        ).to(device).eval()
        with torch.no_grad():
            no_graph_logits, no_graph_aux = no_graph(x, time_mask=mask, return_aux=True)
        if no_graph_logits.shape != (b, 3):
            raise AssertionError("no-graph forward failed")
        if any(m.shape != (b, expected_tg) for m in no_graph_aux["graph_masks"]):
            raise AssertionError("no-graph graph mask shape mismatch")

    print(f"MODEL_REPAIR_SMOKE_OK device={device} shape={(b, t, c, f)}")


if __name__ == "__main__":
    main()
