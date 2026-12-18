# -*- coding: utf-8 -*-
"""稀疏正则对照实验：ℓ2,1(logits) / ℓ2,1(probs) / 行熵 / top-k 尾部 / 硬 top-k。

背景
----
codex 的 fix 3 要求"把 ℓ2,1 从 softmax 后的概率移到 softmax 前的 logits"。
但在概率单纯形上 ‖a_i‖₂ 的最小值点是**均匀分布**（1/√C），
在 logits 上最小化则把所有 logits 压到 0，softmax 之后同样是均匀分布。
两种写法都不稀疏。本脚本用同一模型、同一数据、同一优化器做对照，
用可测指标（归一化行熵、支撑集大小、top-k 质量、row-max、logit_scale）判定。

用法
----
合成数据（秒级，先验证方向）::

    cd project_for_C
    PYTHONPATH=code python scripts/compare_graph_sparsity.py --source synthetic

真实 SEED 特征（需要 cache）::

    PYTHONPATH=code python scripts/compare_graph_sparsity.py --source seed \
        --cache $DATA_ROOT/SEED/cache/seed_de_1s_padded.npz --subjects 1,2,3

产物
----
    results/analysis/graph_sparsity_<source>_<timestamp>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from src.models.badgformer import BADGFormer          # noqa: E402
from src.losses.objectives import graph_sparsity_penalty  # noqa: E402

# 惩罚项 -> (mode, graph_topk)
VARIANTS = {
    "none":        ("none", 0),        # 纯 CE 基线
    "hard_topk":   ("none", 10),       # 硬 top-10 掩码，无惩罚
    "l21_logits":  ("l21_logits", 0),  # codex fix 3
    "l21_probs":   ("l21_probs", 0),
    "entropy":     ("entropy", 0),
    "topk_tail":   ("topk_tail", 0),
}
PENALIZED = {"l21_logits", "l21_probs", "entropy", "topk_tail"}


def make_synthetic(n=120, t=235, c=62, f=5, seed=0):
    """类别相关的通道增益 + AR(1) 时间相关，保证图有可学结构。"""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), n // 3)
    x = rng.standard_normal((len(y), t, c, f)).astype(np.float32)
    for cls in range(3):
        sub = rng.choice(c, size=20, replace=False)
        rows = np.flatnonzero(y == cls)
        x[np.ix_(rows, np.arange(t), sub, np.arange(f))] += 1.5
    # AR(1) 平滑，让相邻时间窗的图有连续性
    for i in range(1, t):
        x[:, i] = 0.7 * x[:, i - 1] + 0.3 * x[:, i]
    return x, y


def load_seed(cache, subjects, sessions="1"):
    from src.data.seed_dataset import SEEDTrials
    base = SEEDTrials(cache, sessions=[int(s) for s in sessions.split(",")])
    keep = np.isin(base.subject, subjects)
    x = base.X[keep].astype(np.float32)
    y = base.y[keep].astype(np.int64)
    mask = base.window_mask[keep]
    s = base.subject[keep]
    tr = np.isin(s, subjects[:-1])
    return x[tr], y[tr], mask[tr], x[~tr], y[~tr], mask[~tr]


@torch.no_grad()
def graph_stats(model, x, time_mask, device, k=10):
    model.eval()
    _, aux = model(x.to(device), time_mask=time_mask.to(device), return_aux=True)
    h_norm, supp, mass, mx = [], [], [], []
    for a, graph_mask in zip(aux["a_learn"], aux["graph_masks"]):
        valid = graph_mask.bool()
        if a.numel() == 0 or not bool(valid.any()):
            continue
        a = a[valid]
        c = a.size(-1)
        p = a.clamp_min(1e-12)
        h = -(p * p.log()).sum(-1).mean().item()
        h_norm.append(h / np.log(c))
        supp.append((a > 1.0 / c).float().sum(-1).mean().item())
        vals, _ = a.topk(min(k, c), dim=-1)
        mass.append(vals.sum(-1).mean().item())
        mx.append(a.max(dim=-1).values.mean().item())
    model.train()
    return {
        "H_norm": float(np.mean(h_norm)),
        "support_at_uniform": float(np.mean(supp)),
        "topk_mass": float(np.mean(mass)),
        "max_prob": float(np.mean(mx)),
        "logit_scale": (
            float(torch.exp(model.graphs.logit_scale).item())
            if model.graphs is not None else None
        ),
    }


def run_variant(name, lam, xtr, ytr, mtr, xev, yev, mev, args, device):
    mode, gtopk = VARIANTS[name]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = BADGFormer(
        n_channels=xtr.shape[2], n_bands=xtr.shape[3], num_classes=3,
        d_model=args.d_model, gcn_hidden=args.gcn_hidden, t_layers=args.t_layers,
        dropout=args.dropout, graph_topk=gtopk, graph_stride=args.graph_stride,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    xtr_t = torch.from_numpy(xtr)
    mtr_t = torch.from_numpy(mtr)
    ytr_t = torch.from_numpy(np.asarray(ytr))
    losses, t0 = [], time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(ytr), (args.batch_size,))
        xb = xtr_t[idx].to(device)
        mb = mtr_t[idx].to(device)
        yb = ytr_t[idx].to(device)
        logits, aux = model(xb, time_mask=mb, return_aux=True)
        loss = ce(logits, yb)
        if lam > 0 and name in PENALIZED:
            pen = graph_sparsity_penalty(mode, aux.get("a_logits"), aux.get("a_learn"),
                                        k=args.k, masks=aux.get("graph_masks"))
            if pen is not None:
                loss = loss + lam * pen
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        pred = model(
            torch.from_numpy(xev).to(device),
            time_mask=torch.from_numpy(mev).to(device),
        ).argmax(-1).cpu().numpy()
    acc = float((pred == np.asarray(yev)).mean())
    stats = graph_stats(
        model, torch.from_numpy(xev[:32]), torch.from_numpy(mev[:32]), device, k=args.k
    )
    stats.update({
        "variant": name, "mode": mode, "lambda": lam, "graph_topk": gtopk,
        "loss_last50": float(np.mean(losses[-50:])),
        "eval_acc": acc,
        "sec": round(time.time() - t0, 1),
    })
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["synthetic", "seed"], default="synthetic")
    p.add_argument("--cache", default=os.path.join(
        os.environ.get("DATA_ROOT", "/root/autodl-tmp"), "SEED", "cache", "seed_de_1s_padded.npz"))
    p.add_argument("--subjects", default="1,2,3", help="seed 模式：前 n-1 个训练，最后一个评估")
    p.add_argument("--sessions", default="1")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--gcn-hidden", type=int, default=32)
    p.add_argument("--t-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--graph-stride", type=int, default=5)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--lams", default="0.1,0.5")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results", "analysis"))
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.source == "synthetic":
        xtr, ytr = make_synthetic(seed=args.seed)
        xev, yev = make_synthetic(n=30, seed=args.seed + 1)
        mtr = np.ones(xtr.shape[:2], dtype=bool)
        mev = np.ones(xev.shape[:2], dtype=bool)
    else:
        subs = [int(s) for s in args.subjects.split(",")]
        xtr, ytr, mtr, xev, yev, mev = load_seed(args.cache, subs, args.sessions)

    print(f"[数据] source={args.source} train={xtr.shape} eval={xev.shape} device={device}")
    lams = [float(v) for v in args.lams.split(",") if v.strip()]

    rows = []
    for name in VARIANTS:
        for lam in ([0.0] if name not in PENALIZED else [0.0] + lams):
            # lam=0 时惩罚无效，只跑一次，避免重复
            if lam == 0.0 and name in PENALIZED:
                continue
            r = run_variant(name, lam, xtr, ytr, mtr, xev, yev, mev, args, device)
            rows.append(r)
            print(f"{name:<12} λ={lam:<4} H_norm={r['H_norm']:.4f} "
                  f"supp={r['support_at_uniform']:.2f} top{args.k}={r['topk_mass']:.4f} "
                  f"maxp={r['max_prob']:.4f} scale={r['logit_scale']:.2f} "
                  f"acc={r['eval_acc']:.3f} loss={r['loss_last50']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(args.out_dir, f"graph_sparsity_{args.source}_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"\n[保存] {path}")

    base = next(r for r in rows if r["variant"] == "none")
    print("\n相对 none 的变化（H_norm 越低越稀疏，support 越小越稀疏）:")
    for r in rows:
        print(f"  {r['variant']:<12} λ={r['lambda']:<4} "
              f"ΔH={r['H_norm'] - base['H_norm']:+.4f} "
              f"Δsupp={r['support_at_uniform'] - base['support_at_uniform']:+.2f} "
              f"Δtopk={r['topk_mass'] - base['topk_mass']:+.4f} "
              f"Δacc={r['eval_acc'] - base['eval_acc']:+.3f}")


if __name__ == "__main__":
    main()
