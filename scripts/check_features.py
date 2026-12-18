# -*- coding: utf-8 -*-
"""
快速验证 DE 特征本身的判别力（不涉及深度模型）。

做法：每个 trial 对时间维取均值 -> 310 维向量 -> LOSO 逻辑回归。
如果这个简单基线的准确率接近 LibEER 的 SVM（约 51%），说明特征没问题，
问题出在 BADG-Former 模型；否则要先改特征（如加 LDS 平滑）。
"""
import argparse
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "code")))

from src.data.seed_dataset import SEEDTrials  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz")
    ap.add_argument("--sessions", default="1")
    ap.add_argument("--pool", default="mean", choices=["mean", "flatten"])
    args = ap.parse_args()

    keep_sessions = [int(s) for s in args.sessions.split(",")]
    base = SEEDTrials(args.cache, sessions=keep_sessions)
    X, y, subj = base.X, base.y, base.subject
    print(f"trials={len(y)}, shape={X.shape}, sessions={keep_sessions}")

    # 池化时间维
    if args.pool == "mean":
        F = base.masked_time_mean()            # (N, C, F)
    else:
        if not np.all(base.lengths == base.lengths[0]):
            raise ValueError(
                "pool=flatten 要求所有 trial 等长。当前缓存含 padding，请改用 pool=mean，"
                "或先制定固定长度窗口协议。"
            )
        F = X.reshape(X.shape[0], -1)          # (N, T*C*F)
    F = F.reshape(len(F), -1)

    accs, f1s = [], []
    for s in sorted(np.unique(subj)):
        tr = subj != s
        te = subj == s
        scaler = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial")
        clf.fit(scaler.transform(F[tr]), y[tr])
        pred = clf.predict(scaler.transform(F[te]))
        a = accuracy_score(y[te], pred)
        f = f1_score(y[te], pred, average="macro", zero_division=0)
        accs.append(a); f1s.append(f)
        print(f"  subj {s:2d}: acc {a:.4f} f1 {f:.4f}")

    print(f"\nLOSO mean acc {np.mean(accs):.4f} +- {np.std(accs, ddof=1):.4f}")
    print(f"LOSO mean f1  {np.mean(f1s):.4f} +- {np.std(f1s, ddof=1):.4f}")


if __name__ == "__main__":
    main()

