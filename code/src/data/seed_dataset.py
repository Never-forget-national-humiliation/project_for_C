# -*- coding: utf-8 -*-
"""
SEED 数据集读取与 DE 特征提取。

输入：$DATA_ROOT/SEED/Preprocessed_EEG/*.mat
输出：缓存 npz，包含
    X: (N_trials, T_max, C, F) float32   # 右侧零填充的逐窗 DE 特征
    lengths: (N_trials,) int64           # 每个 trial 的有效窗口数
    y: (N_trials,) int64                 # 0/1/2
    subject: (N_trials,) int64           # 1..15
    files: (N_trials,) str               # 来源文件名
    trial, session: (N_trials,) int64     # 试次和场次，均从 1 开始

设计要点：
- 1 秒窗、1 秒步长（SEED 原始 trial 的窗口数通常约为 185--265）
- 5 频段 δ θ α β γ
- DE = 0.5 * log(2πe σ²)，σ² 为该频段带通后的窗内方差
- 不做按试次 z-score（会抹掉绝对功率信息）；如需标准化，应在训练集上按 (通道,频段) 统计
"""
from __future__ import annotations

import os
import glob
import re
import tempfile
import warnings
import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

FS = 200
WIN = 200              # 1 秒
STRIDE = 200           # 1 秒步长
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]   # δ θ α β γ
BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]

_SOS = [butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos") for lo, hi in BANDS]


def _de_per_band(trial: np.ndarray) -> np.ndarray:
    """trial: (C, T_samples) -> (C, F, n_win)"""
    C, n = trial.shape
    n_win = (n - WIN) // STRIDE + 1
    if n_win < 1:
        raise ValueError(f"trial 采样点数 {n} 少于一个 {WIN} 点窗口")
    out = np.empty((C, len(BANDS), n_win), dtype=np.float32)
    for bi, sos in enumerate(_SOS):
        # 带通
        filtered = sosfiltfilt(sos, trial, axis=-1)
        # 切窗求方差
        seg = np.stack(
            [filtered[:, i * STRIDE: i * STRIDE + WIN] for i in range(n_win)], axis=0
        )  # (n_win, C, WIN)
        var = seg.var(axis=-1)  # (n_win, C)
        de = 0.5 * np.log(2 * np.pi * np.e * np.maximum(var, 1e-12))
        out[:, bi, :] = de.T
    return out


def _zscore_per_trial(x: np.ndarray) -> np.ndarray:
    """x: (T, C, F)，按试次（跨 T）标准化"""
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1e-6
    return (x - mu) / sd


def trial_number(name):
    match = re.search(r"(\d+)$", name)
    if not match:
        raise ValueError(f"Missing trial number in {name}")
    return int(match.group(1))


def build_cache(eeg_dir: str, cache_path: str, force: bool = False) -> str:
    """从 .mat 构建缓存；已存在则直接返回。"""
    if os.path.exists(cache_path) and not force:
        try:
            with np.load(cache_path, allow_pickle=False) as existing:
                required = {"lengths", "files", "trial", "session", "cache_version"}
                complete = required <= set(existing.files) and existing["cache_version"].tolist() == [3]
        except Exception:
            complete = False
        if complete:
            print(f"[缓存] 已存在，跳过: {cache_path}")
            return cache_path
        raise ValueError("旧缓存或文件不完整。请使用新的 v3 路径，或显式指定 force 重建")

    label_mat = sio.loadmat(os.path.join(eeg_dir, "label.mat"))
    labels = label_mat["label"].ravel().astype(int)
    emotion_map = {-1: 0, 0: 1, 1: 2}
    trial_labels = [emotion_map[int(v)] for v in labels]

    files = sorted(
        f for f in glob.glob(os.path.join(eeg_dir, "*.mat"))
        if os.path.basename(f) not in ("label.mat", "namefile_list.mat", "short_name.mat")
    )
    if not files:
        raise FileNotFoundError(f"未在 {eeg_dir} 找到 SEED .mat 数据文件")
    print(f"[缓存] 找到 {len(files)} 个数据文件")

    X, Y, S, FN, IDs = [], [], [], [], []
    for fi, path in enumerate(files, 1):
        fname = os.path.basename(path)
        subj = int(fname.split("_")[0])
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        keys = [k for k in m if not k.startswith("__")]
        # 按 trial 数字排序，保证与 label.mat 的 15 个标签一一对应
        keys.sort(key=trial_number)
        if list(map(trial_number, keys)) != list(range(1, 16)):
            raise ValueError(f"{fname} trial IDs must be exactly 1..15")
        if len(keys) != len(trial_labels):
            raise ValueError(
                f"{fname} 有 {len(keys)} 个 trial，但 label.mat 有 {len(trial_labels)} 个标签"
            )

        for ti, k in enumerate(keys):
            trial = np.asarray(m[k], dtype=np.float64)  # (62, 47001)
            de = _de_per_band(trial)                    # (C, F, T)
            x = np.transpose(de, (2, 0, 1))             # (T, C, F)
            # 注意：不做按试次 z-score！情绪判别信息主要在 DE 的绝对水平上，
            # 按时间维去均值会把信号一起减掉（实测掉 20 个点）。
            X.append(x.astype(np.float32))
            Y.append(trial_labels[ti])
            S.append(subj)
            FN.append(fname)
            IDs.append(trial_number(k))
        if fi % 5 == 0 or fi == len(files):
            print(f"  处理进度 {fi}/{len(files)}")

    # SEED 各 trial 的采样点数略有差异，窗口数可能不同。
    # 保留每个 trial 的全部窗口，右侧零填充，并保存 lengths 供 mask 使用。
    lengths = np.asarray([x.shape[0] for x in X], dtype=np.int64)
    t_max = int(lengths.max())
    c, f = X[0].shape[1:]
    padded = np.zeros((len(X), t_max, c, f), dtype=np.float32)
    for i, x in enumerate(X):
        padded[i, :x.shape[0]] = x
    X = padded
    print(f"[缓存] 保留全部窗口，T_max={t_max}，T_min={int(lengths.min())}")
    y = np.asarray(Y, dtype=np.int64)
    subject = np.asarray(S, dtype=np.int64)
    file_arr = np.asarray(FN)

    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    # 注意：savez 的 file 是保留参数名，必须用 files=
    session = np.asarray(
        [_FILE_TO_SESSION.get(os.path.basename(str(f)), 0) for f in file_arr],
        dtype=np.int64,
    )
    with tempfile.NamedTemporaryFile(dir=cache_dir or ".", suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        np.savez_compressed(
            tmp_path, X=X, lengths=lengths, y=y, subject=subject, files=file_arr,
            session=session, trial=np.asarray(IDs, dtype=np.int64), cache_version=[3],
        )
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    print(f"[缓存] 已保存: {cache_path}  X={X.shape}")
    return cache_path


# SEED 三个 session 的文件名（与 LibEER read_seed_raw 中的定义一致）
SESSION_FILES = [
    ['1_20131027.mat', '2_20140404.mat', '3_20140603.mat', '4_20140621.mat',
     '5_20140411.mat', '6_20130712.mat', '7_20131027.mat', '8_20140511.mat',
     '9_20140620.mat', '10_20131130.mat', '11_20140618.mat', '12_20131127.mat',
     '13_20140527.mat', '14_20140601.mat', '15_20130709.mat'],
    ['1_20131030.mat', '2_20140413.mat', '3_20140611.mat', '4_20140702.mat',
     '5_20140418.mat', '6_20131016.mat', '7_20131030.mat', '8_20140514.mat',
     '9_20140627.mat', '10_20131204.mat', '11_20140625.mat', '12_20131201.mat',
     '13_20140603.mat', '14_20140615.mat', '15_20131016.mat'],
    ['1_20131107.mat', '2_20140419.mat', '3_20140629.mat', '4_20140705.mat',
     '5_20140506.mat', '6_20131113.mat', '7_20131106.mat', '8_20140521.mat',
     '9_20140704.mat', '10_20131211.mat', '11_20140630.mat', '12_20131207.mat',
     '13_20140610.mat', '14_20140627.mat', '15_20131105.mat'],
]
_FILE_TO_SESSION = {f: si + 1 for si, files in enumerate(SESSION_FILES) for f in files}


class SEEDTrials:
    """按 trial 返回右侧填充的特征、标签和有效时间 mask。"""

    def __init__(self, cache_path: str, subjects=None, sessions=None):
        d = np.load(cache_path, allow_pickle=False)
        X, y, subj = d["X"], d["y"], d["subject"]
        if X.ndim != 4:
            raise ValueError(f"缓存 X 应为四维 (N,T,C,F)，实际为 {X.shape}")
        n = len(y)
        if X.shape[0] != n or np.asarray(subj).shape != (n,):
            raise ValueError("缓存 X、y、subject 的 trial 数不一致")
        files = d["files"]
        if np.asarray(files).shape != (n,):
            raise ValueError("缓存 files 与 y 的 trial 数不一致")
        if "lengths" in d.files:
            lengths = np.asarray(d["lengths"], dtype=np.int64)
        else:
            warnings.warn(
                "缓存缺少 lengths 字段，将把所有窗口视为有效。请用 force=True 重建缓存以避免旧版截断。",
                RuntimeWarning,
                stacklevel=2,
            )
            lengths = np.full(len(y), X.shape[1], dtype=np.int64)
        if lengths.shape != (len(y),):
            raise ValueError(f"lengths shape {lengths.shape} 与 y 长度 {len(y)} 不一致")
        # 若缓存里已有 session 字段则直接用（外部导出的特征），否则由文件名反推
        if "session" in d.files:
            sess = np.asarray(d["session"])
        else:
            sess = np.array([_FILE_TO_SESSION.get(os.path.basename(str(f)), 0) for f in files])
        if sess.shape != (n,):
            raise ValueError("缓存 session 与 y 的 trial 数不一致")

        mask = np.ones(len(y), dtype=bool)
        if subjects is not None:
            mask &= np.isin(subj, subjects)
        if sessions is not None:
            mask &= np.isin(sess, sessions)
        selected_lengths = lengths[mask]
        if np.any(selected_lengths <= 0) or np.any(selected_lengths > X.shape[1]):
            raise ValueError("lengths 必须全部位于 [1, cached_T] 范围内")
        self.X = np.asarray(X[mask], dtype=np.float32)
        self.y = np.asarray(y[mask], dtype=np.int64)
        self.subject = np.asarray(subj[mask], dtype=np.int64)
        self.session = np.asarray(sess[mask], dtype=np.int64)
        self.files = files[mask]
        self.trial = d["trial"][mask] if "trial" in d.files else None
        d.close()
        self.raw_lengths = selected_lengths.copy()
        self.lengths = selected_lengths
        self.window_mask = (
            np.arange(self.X.shape[1])[None, :] < self.lengths[:, None]
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], int(self.y[i])

    def mask_at(self, i: int) -> np.ndarray:
        """返回第 i 个 trial 的有效时间窗 mask。"""
        return self.window_mask[i]

    def masked_time_mean(self) -> np.ndarray:
        """返回按有效窗口平均的 trial 级特征，形状为 (N, C, F)。"""
        weights = self.window_mask.astype(np.float32)[:, :, None, None]
        total = np.maximum(self.lengths, 1).astype(np.float32)[:, None, None]
        return (self.X * weights).sum(axis=1) / total

