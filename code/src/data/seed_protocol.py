"""SEED P3: verify raw headers, construct views and freeze source-only splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

from .seed_dataset import SESSION_FILES, WIN, STRIDE, trial_number, SEEDTrials

CACHE_NAME = "seed_de_1s_v3.npz"
SUBJECTS = tuple(range(1, 16))
TRIALS = tuple(range(1, 16))
LABELS = (2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0)
# kth negative, neutral and positive clip. Frozen independently of model results.
GROUPS = tuple(zip(*([t for t, y in enumerate(LABELS, 1) if y == cls] for cls in range(3))))


def sha256(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def raw_index(raw):
    raw = Path(raw)
    labels = sio.loadmat(raw / "label.mat")["label"].ravel() + 1
    if not np.array_equal(labels, LABELS):
        raise ValueError("Unexpected SEED label.mat or trial order")
    rows = {}
    for ses, names in enumerate(SESSION_FILES, 1):
        for sub, name in enumerate(names, 1):
            entries = sio.whosmat(raw / name)
            if sorted(trial_number(key) for key, _, _ in entries) != list(TRIALS):
                raise ValueError(f"{name}: expected trials 1..15 exactly once")
            for key, shape, _ in entries:
                t = trial_number(key)
                if len(shape) != 2 or shape[0] != 62 or shape[1] < WIN:
                    raise ValueError(f"{name} {key}: {shape}")
                rows[sub, ses, t] = (name, LABELS[t-1], (shape[1]-WIN)//STRIDE + 1)
    return rows


def audit(cache, raw, *, expected_windows=(152730, 185, 265)):
    expected = raw_index(raw)
    with np.load(cache, allow_pickle=False) as data:
        keys = ("subject", "session", "trial", "files", "y", "lengths")
        if data["cache_version"].tolist() != [3] or any(
                data[k].shape != (675,) or (k != "files" and data[k].dtype.kind not in "iu")
                for k in keys):
            raise ValueError("Expected v3 cache with 675 indexed trials")
        x = data["X"]
        n = max(r[2] for r in expected.values())
        if x.shape != (675, n, 62, 5) or x.dtype != np.float32:
            raise ValueError(f"Bad cache tensor {x.shape} {x.dtype}")
        for i, (s, z, t, file, label, length) in enumerate(zip(*(data[k] for k in keys))):
            ref = expected.pop((s, z, t), None)
            if ref != (file, label, length):
                raise ValueError(f"Raw/cache mismatch or duplicate at {i}: {s}/{z}/{t} expected {ref}")
            if not np.isfinite(x[i, :length]).all() or np.any(x[i, length:] != 0):
                raise ValueError(f"Nonfinite data or invalid padding at {i}")
        lengths = data["lengths"]
        if (int(lengths.sum()), int(lengths.min()), n) != expected_windows:
            raise ValueError("Unexpected original SEED window counts")
        return dict(cache_sha256=sha256(cache), version=3, trials=len(lengths),
                    windows=int(lengths.sum()), minimum=int(lengths.min()), maximum=n,
                    raw_index_sha256=fingerprint(sorted(raw_index_row(data))))


def raw_index_row(data):
    return zip(*(data[k].tolist() for k in ("subject", "session", "trial", "y", "lengths")))


def prepare_view(base: SEEDTrials, view, size, seed):
    if base.trial is None or not len(base):
        raise ValueError("v3 trial IDs required")
    base.ids = [f"{s}_{z}_{t}" for s, z, t in zip(base.subject, base.session, base.trial)]
    if len(set(base.ids)) != len(base):
        raise ValueError("Duplicate trial")
    if view == "fixed":
        if size <= 0 or min(base.raw_lengths) < size:
            raise ValueError("Trial too short for fixed view")
        start = (base.raw_lengths - size) // 2
        base.X = np.stack([x[i:i+size] for x, i in zip(base.X, start)])
        base.lengths = np.full(len(base), size, dtype=np.int64)
        base.window_mask = np.ones((len(base), size), dtype=bool)
    elif view == "noise":
        # Maintain only the padding mask. No label or EEG value influences the draw.
        for i, uid in enumerate(base.ids):
            rng = np.random.default_rng([seed, *map(int, uid.split("_"))])
            x = base.X[i, :base.lengths[i]]
            x[:] = rng.standard_normal(x.shape, dtype=np.float32)
    elif view != "full":
        raise ValueError(view)
    return base


def split_keys(subject, sessions, group=0, n_val=1):
    if subject not in SUBJECTS or not 0 <= group <= 5 or not 0 <= n_val < 14:
        raise ValueError("Invalid fold")
    src = [s for s in SUBJECTS if s != subject]
    val = [src[(subject-1+i) % len(src)] for i in range(n_val)]
    held = GROUPS[group-1] if group else ()
    out = dict(train=[], val=[], test=[])
    for s in SUBJECTS:
        for z in sessions:
            for t in TRIALS:
                if held and ((s == subject) != (t in held)):
                    continue
                role = "test" if s == subject else "val" if s in val else "train"
                out[role].append(f"{s}_{z}_{t}")
    return dict(subject=subject, val_subjects=val, held_clips=list(held), **out)


def plan(sessions, subjects=SUBJECTS, joint=False, n_val=1):
    if not sessions or sorted(set(sessions)) != sessions or not set(sessions) <= {1, 2, 3}:
        raise ValueError("Sessions must be unique, sorted and in 1..3")
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("Missing or repeated subject")
    return {f"s{s:02d}_g{g}": split_keys(s, sessions, g, n_val)
            for s in subjects for g in (range(1, 6) if joint else [0])}
