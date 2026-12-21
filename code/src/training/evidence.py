"""Evidence contract for protocol v3. Verification never executes a checkpoint."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import math
import subprocess
from datetime import datetime, timezone, timedelta
from importlib.metadata import version

import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from src.data.seed_protocol import LABELS, SUBJECTS, fingerprint, plan, sha256

ROOT = Path(__file__).resolve().parents[3]
LINEAR = ("Duration", "B0", "B1")
WINDOW = ("RGNN", "DGCNN")
BJ = timezone(timedelta(hours=8))


def now():
    return datetime.now(BJ).isoformat(timespec="seconds")


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def code_sha(formal):
    if formal:
        paths = ["--", "code/src", "scripts", "code/experiments"]
        if git("diff", "--ignore-cr-at-eol", "--name-only", "HEAD", *paths) or git(
                "ls-files", "--others", "--exclude-standard", *paths):
            raise ValueError("Commit code changes before a formal run")
    return git("rev-parse", "HEAD")


def metadata(args, audit, splits):
    import torch
    config = {k: v for k, v in vars(args).items()
              if k not in {"data_root", "out", "cache", "libeer", "force_cache"}}
    if args.variant in WINDOW:
        from .controls import libeer_files
        config["libeer_files"] = libeer_files(args.libeer, args.variant)
    packages = ["torch", "numpy", "scipy", "scikit-learn"]
    if args.variant == "RGNN":
        packages.append("torch-geometric")
    return dict(protocol="SEED-P3-v3", kind="smoke" if args.debug else "formal",
                git_sha=code_sha(not args.debug), config=config, config_hash=fingerprint(config),
                split_hash=fingerprint(splits), audit=audit, created_bjt=now(),
                versions={p: version(p) for p in packages}, python=platform.python_version(),
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None)


def scores(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    recall = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return dict(n=len(y), correct=int((y == pred).sum()), acc=float((y == pred).mean()),
                macro_f1=float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                balanced_acc=float(recall.mean()), recall=recall.tolist())


def summary(rows):
    per_subject = {}
    for s in sorted({r["subject"] for r in rows}):
        own = [r for r in rows if r["subject"] == s]
        per_subject[str(s)] = scores([r["label"] for r in own], [r["prediction"] for r in own])
    y = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    result = dict(per_subject=per_subject, confusion_matrix=confusion_matrix(
        y, pred, labels=[0, 1, 2]).tolist(), per_class_f1=f1_score(
            y, pred, labels=[0, 1, 2], average=None, zero_division=0).tolist())
    for key, suffix in [("acc", "acc"), ("macro_f1", "f1"), ("balanced_acc", "balanced_acc")]:
        x = [v[key] for v in per_subject.values()]
        result["mean_" + suffix] = float(np.mean(x))
        result["std_" + suffix] = float(np.std(x, ddof=1)) if len(x) > 1 else None
    return result


def make_rows(base, idx, logits, fold, variant):
    kind = {"B1": "svm_margin", "B0": "logistic", "Duration": "frequency"}.get(variant, "logits")
    rows = []
    for i, value in zip(idx, logits):
        value = np.asarray(value, dtype=float)
        prob = value if kind == "frequency" else softmax(value)
        rows.append(dict(id=base.ids[i], fold=fold, subject=int(base.subject[i]),
                         session=int(base.session[i]), trial=int(base.trial[i]),
                         original_length=int(base.raw_lengths[i]), length=int(base.lengths[i]),
                         label=int(base.y[i]), prediction=int(value.argmax()), score_type=kind,
                         scores=value.tolist(), probabilities=None if kind == "svm_margin" else prob.tolist()))
    return rows


def required(splits, variant):
    paths = ["run.json", "splits.json", "metrics.json", "predictions.json", "labels.npy",
             "predictions.npy", "epochs.jsonl", "run.log"]
    for fold in splits:
        paths.append("weights/" + fold + (".npz" if variant in LINEAR else ".pt"))
        if variant in WINDOW:
            paths.append("windows/" + fold + ".npz")
    return paths


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_trials(out, splits, config):
    rows = read(out / "predictions.json")
    ids = [(k, uid) for k, split in splits.items() for uid in split["test"]]
    check([(r["fold"], r["id"]) for r in rows] == ids, "Missing, duplicate or reordered trial")
    for row in rows:
        sub, ses, t = map(int, row["id"].split("_"))
        value = np.asarray(row["scores"])
        check((sub, ses, t, LABELS[t-1]) == (row["subject"], row["session"], row["trial"], row["label"]),
              "Identity or label mismatch")
        check(value.shape == (3,) and np.isfinite(value).all() and row["prediction"] == value.argmax(),
              "Invalid scores or prediction")
        length = config["fixed_length"] if config["view"] == "fixed" else row["original_length"]
        check(0 < row["length"] == length <= row["original_length"], "Invalid view length")
        variant = config["variant"]
        prob = row["probabilities"]
        if variant == "B1":
            check(prob is None and row["score_type"] == "svm_margin", "SVM scores are margins")
        else:
            check(np.shape(prob) == (3,) and np.min(prob) >= 0 and np.isclose(sum(prob), 1)
                  and np.allclose(prob, value if variant == "Duration" else softmax(value)),
                  "Inconsistent probabilities")
    for name, field in (("labels", "label"), ("predictions", "prediction")):
        check(np.array_equal(np.load(out / (name + ".npy"), allow_pickle=False),
                             [r[field] for r in rows]), name + " mismatch")
    return rows


def check_logs(out, run, splits, metrics, rows):
    logs = {k: [] for k in splits}
    for line in (out / "epochs.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        logs[item["fold"]].append(item)
    cfg = run["config"]
    variant = cfg["variant"]
    n = 1 if variant in LINEAR else cfg["epochs"]
    for fold, history in logs.items():
        check([item["epoch"] for item in history] == list(range(1, n+1)), f"{fold}: epoch log")
        metric = cfg["select_metric"]
        if variant in LINEAR or not cfg["val_subjects"]:
            best = n
        else:
            values = [item["val"][metric] for item in history]
            check(np.isfinite(values).all() and min(values) >= 0 and max(values) <= 1, "Invalid validation")
            best = int(np.argmax(values)) + 1
        record = metrics["folds"][fold]
        check(record["best_epoch"] == best, f"{fold}: selected checkpoint mismatch")
        ext = ".npz" if variant in LINEAR else ".pt"
        check(sha256(out / "weights" / (fold + ext)) == record["weight_sha256"], f"{fold}: weights")
        if variant in WINDOW:
            with np.load(out / "windows" / (fold + ".npz"), allow_pickle=False) as d:
                own = [r for r in rows if r["fold"] == fold]
                lengths = [r["length"] for r in own]
                check(np.array_equal(d["ids"], np.repeat([r["id"] for r in own], lengths))
                      and np.array_equal(d["labels"], np.repeat([r["label"] for r in own], lengths)),
                      "Window identity or count mismatch")
                check(d["logits"].shape == (sum(lengths), 3)
                      and same_metric(scores(d["labels"], d["logits"].argmax(1)), record["window"]),
                      "Window metrics mismatch")
                means = [x.mean(0) for x in np.split(d["logits"], np.cumsum(lengths)[:-1])]
                check(np.allclose(means, [r["scores"] for r in own]), "Window aggregation mismatch")


def same_metric(x, y):
    # Last-bit differences between library builds must not invalidate an intact ZIP.
    if isinstance(y, dict):
        return isinstance(x, dict) and x.keys() == y.keys() and all(same_metric(x[k], v) for k, v in y.items())
    if isinstance(y, list):
        return isinstance(x, list) and len(x) == len(y) and all(same_metric(a, b) for a, b in zip(x, y))
    if isinstance(y, float):
        return math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
    return x == y


def verify(out, *, sealing=False, smoke=False):
    out = Path(out)
    run = read(out / "run.json")
    config = run["config"]
    check(run["protocol"] == "SEED-P3-v3" and run["kind"] == ("smoke" if smoke else "formal")
          and config["debug"] == smoke, "Wrong protocol or smoke status")
    check(run["config_hash"] == fingerprint(config), "Config hash mismatch")
    splits = read(out / "splits.json")
    expected = plan(config["sessions"], config["subjects"] if smoke else SUBJECTS,
                    config["joint"], config["val_subjects"])
    check(splits == expected and run["split_hash"] == fingerprint(splits), "Split mismatch")
    if not smoke:
        check(len(run["git_sha"]) == 40 and len(run["audit"]["cache_sha256"]) == 64
              and run["audit"]["windows"] == 152730 and run["audit"]["version"] == 3,
              "Missing source or cache digest")
        check(config["subjects"] == list(SUBJECTS) and config["select_metric"] == "macro_f1"
              and config["val_subjects"] == 1 and run["audit"]["trials"] == 675,
              "Incomplete formal protocol")
    files = {}
    for path in required(splits, config["variant"]):
        f = out / path
        check(f.is_file() and not f.is_symlink() and f.stat().st_size and
              out.resolve() in f.resolve().parents, "Missing or invalid " + path)
        files[path] = sha256(f)
    manifest = dict(schema=1, git_sha=run["git_sha"], files=files)
    if not sealing:
        check(not (out / "manifest.json").is_symlink(), "Invalid manifest")
        check(read(out / "manifest.json") == manifest, "Evidence SHA-256 mismatch")
    rows = check_trials(out, splits, config)
    metrics = read(out / "metrics.json")
    for key in ("git_sha", "config_hash", "split_hash", "config", "audit", "kind", "protocol"):
        check(metrics[key] == run[key], "Provenance mismatch")
    for key, value in summary(rows).items():
        check(same_metric(metrics[key], value), "Cannot reproduce " + key)
    check_logs(out, run, splits, metrics, rows)
    check(metrics["seed"] == config["seed"] and metrics["model"] == config["variant"], "Wrong model or seed")
    if sealing:
        dump(out / "manifest.json", manifest)
    return manifest
