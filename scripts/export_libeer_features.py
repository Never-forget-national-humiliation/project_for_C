# -*- coding: utf-8 -*-
"""
导出 LibEER 的 DE_LDS 特征为统一 npz（用于归因实验）。

在 eeg_libeer 环境、LibEER/LibEER 目录下运行：
    cd code/baselines/LibEER/LibEER
    /root/miniconda3/envs/eeg_libeer/bin/python /path/to/export_libeer_features.py \
        --out /root/autodl-tmp/SEED/cache/libeer_de_lds_s1.npz

输出：
    X (N, T, C, F), y (N,), subject (N,), session (N,), files (N,)
"""
import argparse
import os
import sys

import numpy as np

from config.setting import Setting
from data_utils.load_data import get_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/root/autodl-tmp")
    ap.add_argument("--out", default="/root/autodl-tmp/SEED/cache/libeer_de_lds_s1.npz")
    ap.add_argument("--session", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--eog-clean", action="store_true")
    args = ap.parse_args()

    s = Setting(
        dataset="seed_raw", dataset_path=os.path.join(args.data_root, "SEED"),
        feature_type="de_lds", time_window=1, overlap=0,
        sample_length=1, stride=1, seed=2024,
        experiment_mode="subject-independent", normalize=False,
        onehot=False, sessions=[args.session], eog_clean=args.eog_clean,
    )
    d, l, c, fd, nc = get_data(s)
    print(f"loaded: sessions={len(d)} subjects={len(d[0])} trials={len(d[0][0])}, shape={np.asarray(d[0][0][0]).shape}")

    si = args.session - 1
    X, y, subj, sess = [], [], [], []
    for ui in range(len(d[si])):
        for ti in range(len(d[si][ui])):
            arr = np.asarray(d[si][ui][ti], dtype=np.float32)
            if arr.ndim == 2:            # (C, F) -> 单窗口
                arr = arr[None]
            X.append(arr)
            lab = np.asarray(l[si][ui][ti])
            # LibEER 在 onehot=False 时返回的是每个样本的标量标签（同一 trial 内相同），
            # 不能对数组用 argmax（会全部变成 0）；只在确实是 one-hot 时才 argmax
            if lab.ndim == 0:
                label = int(lab)
            elif lab.shape[-1] == nc and lab.max() <= 1:
                label = int(lab.reshape(-1, nc)[0].argmax())
            else:
                label = int(lab.reshape(-1)[0])
            y.append(label)
            subj.append(ui + 1)
            sess.append(args.session)

    # 各 trial 窗口数可能不同，统一截断到最短
    t_min = min(a.shape[0] for a in X)
    X = [a[:t_min] for a in X]
    print(f"统一窗口数 T={t_min}")
    X = np.stack(X)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out, X=X, y=np.asarray(y, dtype=np.int64),
        subject=np.asarray(subj, dtype=np.int64),
        session=np.asarray(sess, dtype=np.int64),
        files=np.asarray([f"libeer_s{args.session}"] * len(y)),
    )
    print(f"saved {out}  X={X.shape}  y={len(y)}")


if __name__ == "__main__":
    sys.exit(main())

