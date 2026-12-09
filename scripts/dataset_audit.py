# -*- coding: utf-8 -*-
"""数据审计：生成 dataset_manifest.json。

回应外部评审的三点质疑：
1. 缓存 `seed_de_1s.npz` 是否真的包含 session 1/2/3；
2. 总 trial 数、各 session / 各被试的 trial 数；
3. 当前缓存是否仍受"截断到最短 trial"影响，截断损失多少。

原始 trial 窗口数用 ``scipy.io.whosmat`` 读取 .mat 文件头得到，不加载数据。

用法::

    cd project_for_C
    PYTHONPATH=code python scripts/dataset_audit.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import scipy.io as sio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from src.data.seed_dataset import _FILE_TO_SESSION  # noqa: E402

CACHE = os.environ.get(
    "SEED_CACHE", "/root/autodl-tmp/SEED/cache/seed_de_1s.npz")
EEG_DIR = os.environ.get(
    "SEED_RAW", "/root/autodl-tmp/SEED/Preprocessed_EEG")
OUT = os.path.join(ROOT, "docs", "evidence", "dataset_manifest.json")
WIN, STRIDE = 200, 200


def original_window_counts(eeg_dir: str) -> dict:
    """用 whosmat 读文件头，返回每个 trial 的原始窗口数统计。"""
    counts = []
    per_file = {}
    for path in sorted(glob.glob(os.path.join(eeg_dir, "*.mat"))):
        name = os.path.basename(path)
        if name in ("label.mat", "namefile_list.mat", "short_name.mat"):
            continue
        ws = sio.whosmat(path)
        wins = [(int(shape[1]) - WIN) // STRIDE + 1 for _n, shape, _t in ws]
        per_file[name] = {
            "n_trials": len(wins),
            "windows_list": [int(w) for w in wins],
            "samples_min": int(min(shape[1] for _n, shape, _t in ws)),
            "samples_max": int(max(shape[1] for _n, shape, _t in ws)),
            "windows_min": int(min(wins)),
            "windows_max": int(max(wins)),
        }
        counts.extend(wins)
    counts = np.asarray(counts)
    return {
        "n_trials": int(len(counts)),
        "windows": {
            "min": int(counts.min()),
            "median": int(np.median(counts)),
            "max": int(counts.max()),
            "mean": round(float(counts.mean()), 2),
        },
        "histogram": {str(int(k)): int(v)
                      for k, v in zip(*np.unique(counts, return_counts=True))},
        "per_file": per_file,
    }


def main():
    d = np.load(CACHE, allow_pickle=True)
    X, y, subj = d["X"], d["y"], d["subject"]
    files = [str(f) for f in d["files"]]
    sess = np.asarray([_FILE_TO_SESSION.get(f.split("/")[-1], 0) for f in files])

    t_min = int(X.shape[1])
    orig = original_window_counts(EEG_DIR)

    # 精确的窗口保留比例：按每个 trial 的原始窗口数与截断后窗口数加权
    total_orig = total_kept = unaffected = n_trials_total = 0
    for f in files:
        info = orig["per_file"][f.split("/")[-1]]
        for w in info["windows_list"]:      # 逐 trial 精确统计
            n_trials_total += 1
            total_orig += w
            total_kept += min(w, t_min)
            unaffected += 1 if w <= t_min else 0

    with open(CACHE, "rb") as fh:
        h = hashlib.md5()
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()

    manifest = {
        "cache_path": CACHE,
        "cache_mtime": os.path.getmtime(CACHE),
        "cache_size_mb": round(os.path.getsize(CACHE) / 2**20, 1),
        "cache_md5": digest,
        "fields": list(d.files),
        "n_trials": int(len(y)),
        "n_subjects": int(len(set(subj.tolist()))),
        "n_unique_files": int(len(set(files))),
        "session_counts": {str(k): int(v) for k, v in sorted(Counter(sess.tolist()).items())},
        "subjects_per_session": {
            str(s): sorted({int(x) for x, ss in zip(subj, sess) if ss == s})
            for s in sorted(set(sess.tolist()))
        },
        "trials_per_subject": {str(s): int((subj == s).sum())
                               for s in sorted(set(subj.tolist()))},
        "label_counts": {str(k): int(v) for k, v in sorted(Counter(y.tolist()).items())},
        "feature_shape": list(X.shape),
        "feature_dtype": str(X.dtype),
        "has_nan": bool(np.isnan(X).any()),
        "has_inf": bool(np.isinf(X).any()),
        "cached_windows_per_trial": t_min,
        "original_windows": orig["windows"],
        "original_window_histogram": orig["histogram"],
        "truncation": {
            "cached_T": t_min,
            "window_kept_ratio": round(total_kept / total_orig, 4),
            "trials_unaffected_ratio": round(unaffected / max(n_trials_total, 1), 4),
            "note": "逐 trial 精确统计（每个 .mat 内 15 个 trial 的窗口数分别计入）",
        },
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"[写出] {OUT}")
    print(f"  trials={manifest['n_trials']} subjects={manifest['n_subjects']} "
          f"files={manifest['n_unique_files']}")
    print(f"  session_counts={manifest['session_counts']}")
    print(f"  labels={manifest['label_counts']}  shape={manifest['feature_shape']} "
          f"nan={manifest['has_nan']} inf={manifest['has_inf']}")
    print(f"  缓存 T={t_min}；原始窗口 min/median/max="
          f"{orig['windows']['min']}/{orig['windows']['median']}/{orig['windows']['max']}")
    print(f"  窗口保留比例≈{manifest['truncation']['window_kept_ratio']}")


if __name__ == "__main__":
    main()
