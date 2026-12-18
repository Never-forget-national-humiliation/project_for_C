# -*- coding: utf-8 -*-
"""数据审计：生成 dataset_manifest.json。

回应外部评审的三点质疑：
1. 缓存 `seed_de_1s_padded.npz` 是否真的包含 session 1/2/3；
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
    "SEED_CACHE", "/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz")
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
    lengths_present = "lengths" in d.files
    lengths = (np.asarray(d["lengths"], dtype=np.int64)
               if lengths_present else np.full(len(y), X.shape[1]))
    files = [str(f) for f in d["files"]]
    sess = np.asarray([_FILE_TO_SESSION.get(f.split("/")[-1], 0) for f in files])

    cached_t = int(X.shape[1])
    if lengths.shape != (len(y),):
        raise ValueError(f"lengths shape {lengths.shape} != {(len(y),)}")
    if np.any(lengths <= 0) or np.any(lengths > cached_t):
        raise ValueError("lengths must be positive and no larger than cached T")
    orig = original_window_counts(EEG_DIR)

    # 与原始 .mat 的窗口数逐 trial 对齐。新缓存保留全部窗口，旧缓存则按
    # cached_t 截断，因此同一字段可以继续用于历史审计对比。
    total_orig = total_kept = unaffected = n_trials_total = 0
    for f in files:
        info = orig["per_file"][f.split("/")[-1]]
        for w in info["windows_list"]:      # 逐 trial 精确统计
            n_trials_total += 1
            total_orig += w
            total_kept += int(w) if lengths_present else min(w, cached_t)
            unaffected += 1 if lengths_present or w <= cached_t else 0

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
        "lengths_present": lengths_present,
        "valid_windows_total": int(lengths.sum()),
        "padding_ratio": round(float(1.0 - lengths.sum() / max(len(lengths) * X.shape[1], 1)), 4),
        "cached_windows_per_trial": cached_t,
        "cached_max_windows": cached_t,
        "original_windows": orig["windows"],
        "original_window_histogram": orig["histogram"],
        "truncation": {
            "cached_T": cached_t,
            "window_kept_ratio": round(total_kept / total_orig, 4),
            "trials_unaffected_ratio": round(unaffected / max(n_trials_total, 1), 4),
            "note": ("当前缓存保留每个 trial 的全部窗口并在右侧补零；"
                     "旧缓存才会把窗口截断到 cached_T。" if lengths_present else
                     "旧缓存按每个 trial 的窗口数截断到 cached_T。"),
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
    print(f"  缓存 T={cached_t}；原始窗口 min/median/max="
          f"{orig['windows']['min']}/{orig['windows']['median']}/{orig['windows']['max']}")
    print(f"  有效窗口={manifest['valid_windows_total']}；补零比例≈{manifest['padding_ratio']}；"
          f"窗口保留比例≈{manifest['truncation']['window_kept_ratio']}")


if __name__ == "__main__":
    main()
