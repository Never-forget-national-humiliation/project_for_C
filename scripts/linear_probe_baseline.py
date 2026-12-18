# -*- coding: utf-8 -*-
"""线性基线（可在论文中作为 sanity floor）。

口径（必须和深度模型区分开）：
    输入是 **trial 级时间平均 DE**（只对每个 trial 的有效窗口取均值 → 310 维），
    不是逐窗序列。它是 "trial-level temporal-average linear probe"，
    不能描述成与 BADG-Former 等价的数据协议。

协议：
    - 外层：15 折 LOSO，目标被试完全不参与训练/标准化/选超参；
    - 内层：从源被试中确定性轮换留 2 个做验证，用于选 C；
    - 标准化：StandardScaler 只在训练被试上 fit；
    - 指标：逐被试 acc / macro-F1，报 mean ± std（样本标准差）。

用法::

    cd project_for_C
    PYTHONPATH=code python scripts/linear_probe_baseline.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from src.data.seed_dataset import SEEDTrials  # noqa: E402

CACHE = os.environ.get("SEED_CACHE", "/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz")


def make_clf(name: str, C: float = 1.0):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(max_iter=5000, C=C)
    if name == "linsvm":
        return LinearSVC(C=C, dual=False, max_iter=100000, tol=1e-4)
    raise ValueError(name)


def loso_probe(X, y, subj, clf_name, grid, n_val=2, scaler='std'):
    """返回逐被试指标 dict。"""
    subs = sorted(set(subj.tolist()))
    per = {}
    for fold, test_subj in enumerate(subs, 1):
        src = [s for s in subs if s != test_subj]
        te = subj == test_subj
        # 内层验证：从源被试里确定性轮换留 n_val 个
        start = (fold - 1) % len(src)
        val_subs = [src[(start + i) % len(src)] for i in range(min(n_val, len(src) - 1))]
        va = np.isin(subj, val_subs)
        tr = (~te) & (~va)

        if scaler == "std":
            sc = StandardScaler().fit(X[tr])
            Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
        else:                       # 不标准化，直接送原始 DE
            Xtr, Xva = X[tr], X[va]

        best_C, best_score = grid[0], -1.0
        for C in grid:
            m = make_clf(clf_name, C).fit(Xtr, y[tr])
            s = f1_score(y[va], m.predict(Xva), average="macro")
            if s > best_score:
                best_C, best_score = C, s

        # 用选出的 C 在**全部源被试**上重训（含验证被试），再评目标被试
        if scaler == "std":
            sc2 = StandardScaler().fit(X[~te])
            m = make_clf(clf_name, best_C).fit(sc2.transform(X[~te]), y[~te])
            pred = m.predict(sc2.transform(X[te]))
        else:
            m = make_clf(clf_name, best_C).fit(X[~te], y[~te])
            pred = m.predict(X[te])
        per[str(test_subj)] = {
            "acc": float(accuracy_score(y[te], pred)),
            "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
            "C": best_C if clf_name != "majority" else None,
            "n_test": int(te.sum()),
        }
    return per


def summarize(per):
    a = np.array([v["acc"] for v in per.values()])
    f = np.array([v["macro_f1"] for v in per.values()])
    return {"acc_mean": round(float(a.mean()), 4),
            "acc_std": round(float(a.std(ddof=1)), 4),
            "f1_mean": round(float(f.mean()), 4),
            "f1_std": round(float(f.std(ddof=1)), 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", nargs="+", default=["1"])
    p.add_argument("--grid", default="1e-4,1e-3,1e-2,1e-1,1,10,100")
    p.add_argument("--scaler", choices=["std", "none"], default="std")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results", "analysis"))
    args = p.parse_args()

    sessions = [int(s) for s in args.sessions]
    grid = [float(v) for v in args.grid.split(",")]
    base = SEEDTrials(CACHE, sessions=sessions)
    N = len(base.y)
    X = base.masked_time_mean().reshape(N, -1).astype(np.float64)
    y, subj = base.y, base.subject

    tag = "sess" + "-".join(str(s) for s in sessions) + ("" if args.scaler == "std" else "_raw")
    print(f"[数据] sessions={sessions} trials={N} 特征={X.shape[1]} 被试={len(set(subj.tolist()))}")
    print(f"[协议] LOSO；内层留 2 个源被试选 C；C 网格={grid}；scaler={args.scaler}")

    out = {"sessions": sessions, "n_trials": int(N), "feature": "trial-mean DE",
           "scaler": args.scaler,
           "protocol": "LOSO, inner 2-subject validation for C", "results": {}}
    for name in ["majority", "logreg", "linsvm"]:
        per = loso_probe(X, y, subj, name, grid, scaler=args.scaler)
        s = summarize(per)
        out["results"][name] = {"per_subject": per, **s}
        print(f"{name:<9} acc={s['acc_mean']:.4f}±{s['acc_std']:.4f} "
              f"F1={s['f1_mean']:.4f}±{s['f1_std']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"linear_probe_{tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"[保存] {path}")


if __name__ == "__main__":
    main()
