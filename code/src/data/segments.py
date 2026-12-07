# -*- coding: utf-8 -*-
"""窗口级训练的数据构造：把 trial 切成固定长度片段，并预计算试次级 FC。"""
from __future__ import annotations

import numpy as np


def trial_fc(x: np.ndarray, topk: int = 10) -> np.ndarray:
    """x: (T, C, F) -> (F, C, C)，试次内跨窗口皮尔逊相关，top-k 稀疏化 + 行归一化。"""
    t, c, f = x.shape
    out = np.zeros((f, c, c), dtype=np.float32)
    for bi in range(f):
        xb = x[:, :, bi]
        xc = xb - xb.mean(axis=0, keepdims=True)
        std = xc.std(axis=0) + 1e-6
        corr = (xc.T @ xc) / max(t - 1, 1) / np.outer(std, std)
        corr = np.maximum(corr, 0.0)
        if topk and topk < c:
            idx = np.argpartition(-corr, topk, axis=1)[:, :topk]
            mask = np.zeros_like(corr, dtype=bool)
            np.put_along_axis(mask, idx, True, axis=1)
            corr = corr * mask
        np.fill_diagonal(corr, 1.0)
        corr = corr / (corr.sum(axis=1, keepdims=True) + 1e-8)
        out[bi] = corr
    return out


def build_segments(X: np.ndarray, y: np.ndarray, indices, seg_len: int,
                   topk: int = 10):
    """把指定 trial 切成不重叠片段。

    返回：
        segs   : (N_seg, K, C, F)
        labels : (N_seg,)
        tids   : (N_seg,)  每个片段所属 trial 在 X 中的下标（用于测试时聚合）
        fcs    : (N_seg, F, C, C)
    """
    segs, labels, tids, fcs = [], [], [], []
    for i in indices:
        x = X[i]
        t = x.shape[0]
        n = t // seg_len
        if n == 0:
            continue
        fc = trial_fc(x, topk=topk)
        for s in range(n):
            segs.append(x[s * seg_len:(s + 1) * seg_len])
            labels.append(y[i])
            tids.append(i)
            fcs.append(fc)
    return (np.stack(segs).astype(np.float32),
            np.asarray(labels, dtype=np.int64),
            np.asarray(tids, dtype=np.int64),
            np.stack(fcs).astype(np.float32))

