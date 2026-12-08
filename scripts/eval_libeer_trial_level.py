#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 LibEER 的 window-level 测试预测聚合回 trial，生成 window/trial 两套指标。

前置：训练时由 patched Trainer/training.py 保存每个 fold 的
    <fold_dir>/test_predictions.npz
包含：
    logits       (N_windows, num_classes)
    labels       (N_windows,)
    trial_ids    (N_windows,)  # 例如 "3_1" = subject 3, trial 1

用法：
    python scripts/eval_libeer_trial_level.py \
        --run-dir /root/autodl-tmp/work/LibEER_run/result/DGCNN/seed_sub_independent_leave_one_out_val_setting \
        --out results/SEED_LOSO/LibEER-DGCNN_seed2024/trial_metrics.json
"""
import argparse
import glob
import json
import os
import statistics

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def metrics_from_logits(logits, labels):
    preds = np.argmax(logits, axis=-1)
    return {
        "acc": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def aggregate_trial(logits, labels, trial_ids):
    """Group window logits by trial id, average logits, then classify."""
    groups = {}
    order = []
    for i, tid in enumerate(trial_ids):
        tid = str(tid)
        if tid not in groups:
            groups[tid] = {"logits": [], "labels": []}
            order.append(tid)
        groups[tid]["logits"].append(logits[i])
        groups[tid]["labels"].append(int(labels[i]))

    trial_logits, trial_labels = [], []
    for tid in order:
        g = groups[tid]
        trial_logits.append(np.mean(np.stack(g["logits"], axis=0), axis=0))
        # trial 内标签应一致；若不一致，取众数
        vals, counts = np.unique(g["labels"], return_counts=True)
        trial_labels.append(int(vals[np.argmax(counts)]))
    return np.stack(trial_logits, axis=0), np.asarray(trial_labels, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="包含 fold*/test_predictions.npz 的目录")
    ap.add_argument("--out", required=True, help="输出 trial_metrics.json")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run_dir, "fold*", "test_predictions.npz")))
    if not files:
        print(f"[错误] 没有找到 {args.run_dir}/fold*/test_predictions.npz")
        return 1

    per_fold = []
    for path in files:
        d = np.load(path, allow_pickle=True)
        logits = np.asarray(d["logits"])
        labels = np.asarray(d["labels"])
        if labels.ndim == 2:
            # LibEER 使用 one-hot 标签
            labels = labels.argmax(axis=1)
        labels = labels.astype(np.int64)
        trial_ids = np.asarray(d["trial_ids"]).astype(str)
        if logits.shape[0] != labels.shape[0] or logits.shape[0] != trial_ids.shape[0]:
            print(f"[警告] 跳过长度不一致的 {path}")
            continue

        win = metrics_from_logits(logits, labels)
        trial_logits, trial_labels = aggregate_trial(logits, labels, trial_ids)
        trial = metrics_from_logits(trial_logits, trial_labels)

        fold = os.path.basename(os.path.dirname(path))
        per_fold.append({
            "fold": fold,
            "n_windows": int(len(labels)),
            "n_trials": int(len(trial_labels)),
            "window": win,
            "trial": trial,
        })
        print(f"{fold}: windows={len(labels):5d} trials={len(trial_labels):2d} "
              f"| window acc={win['acc']:.4f} f1={win['macro_f1']:.4f} "
              f"| trial acc={trial['acc']:.4f} f1={trial['macro_f1']:.4f}")

    if not per_fold:
        print("[错误] 没有可用的 fold 预测")
        return 1

    def mean_std(key, sub):
        vals = [f[sub][key] for f in per_fold]
        return {
            "mean": float(np.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else None,
        }

    result = {
        "run_dir": os.path.abspath(args.run_dir),
        "num_folds": len(per_fold),
        "per_fold": per_fold,
        "window": {
            "acc": mean_std("acc", "window"),
            "macro_f1": mean_std("macro_f1", "window"),
        },
        "trial": {
            "acc": mean_std("acc", "trial"),
            "macro_f1": mean_std("macro_f1", "trial"),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {args.out}")
    print(f"window: acc {result['window']['acc']['mean']:.4f} ± {result['window']['acc']['std']:.4f}, "
          f"f1 {result['window']['macro_f1']['mean']:.4f} ± {result['window']['macro_f1']['std']:.4f}")
    print(f"trial : acc {result['trial']['acc']['mean']:.4f} ± {result['trial']['acc']['std']:.4f}, "
          f"f1 {result['trial']['macro_f1']['mean']:.4f} ± {result['trial']['macro_f1']['std']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
