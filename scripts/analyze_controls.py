"""Subject-paired analysis of published, matched v3 results. Reject partial matrices."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from archive_experiment import receipt
from analyze_codex_repair_results import comparisons, SUBJECTS
from run_controls import MAIN, SEEDS
from src.training.evidence import check, dump, read

PAIRS = [("B3", "B2"), ("B4", "B2"), ("B5", "B2"), ("B6", "B2"),
         ("B7", "B2"), ("B7", "Static")]


def analyze(root, mode, seeds, sessions, remote):
    joint = mode == "joint"
    variants = {
        "controls": MAIN,
        "joint": ("B0", "B1", "B2", "Static", "B7"),
        "libeer": ("B0", "B1", "B2", "B7", "DGCNN", "RGNN"),
    }[mode]
    report = dict(stage=mode, seeds=seeds, sessions=sessions, unit="subject",
                  status="five-seed" if tuple(seeds) == SEEDS else "screening",
                  configs={}, sources={}, comparisons={})
    vectors = {}
    identity = None
    shared = None
    for variant in variants:
        samples, records = [], []
        fixed = None
        for seed in seeds:
            name = f"{variant}-fixed-s{sessions.replace(',', '')}-seed{seed}" + ("-joint" if joint else "")
            out = root / name
            proof = receipt(out, remote=remote or tuple(seeds) == SEEDS)
            m = read(out / "metrics.json")
            cfg = m["config"]
            check(cfg["seed"] == seed and cfg["variant"] == variant and cfg["joint"] == joint
                  and cfg["view"] == "fixed" and cfg["fixed_length"] == 180 and
                  cfg["sessions"] == list(map(int, sessions.split(","))), "Mismatched " + name)
            key = (m["git_sha"], m["split_hash"], m["audit"]["cache_sha256"])
            identity = identity or key
            check(key == identity, "Do not mix commits, splits or data")
            from src.training.train_loso import options
            # Match the complete frozen CLI, including graph-source switches and loss weights.
            flags = ["--variant", variant, "--seed", str(seed), "--out", "check",
                     "--sessions", sessions, "--device", cfg["device"],
                     "--batch-size", "32" if variant in ("DGCNN", "RGNN") else "16"]
            if joint:
                flags.append("--joint")
            spec = vars(options(flags))
            for option in ("data_root", "out", "cache", "libeer", "force_cache"):
                spec.pop(option)
            check(spec == {k: v for k, v in cfg.items() if k != "libeer_files"},
                  f"Protocol deviation in {name}")
            signature = {k: v for k, v in cfg.items() if k != "seed"}
            fixed = fixed or signature
            check(fixed == signature, "Configuration changed between seeds")
            if variant not in ("B0", "B1"):
                check(cfg["epochs"] == 60, "Wrong epoch budget")
                if variant in MAIN:
                    common = {k: v for k, v in signature.items()
                              if k not in {"variant", "graph_mode", "no_graph", "band_fusion"}}
                    shared = shared or common
                    check(shared == common, "Different backbone or optimizer")
            samples.append(m["per_subject"])
            records.append(dict(url=proof["url"], sha256=proof["sha256"], config=m["config_hash"]))
        report["sources"][variant] = records
        vectors[variant] = {}
        results = report["configs"][variant] = {}
        for metric in ("macro_f1", "acc", "balanced_acc"):
            val = np.array([[s[i][metric] for i in SUBJECTS] for s in samples])
            sub = val.mean(axis=0)
            if metric == "acc":
                correct = np.array([[s[i]["correct"] for i in SUBJECTS] for s in samples])
                sub = correct.sum(axis=0)/(len(seeds)*samples[0]["1"]["n"])
            vectors[variant][metric] = sub
            results[metric] = dict(mean=float(sub.mean()), subject_sd=float(sub.std(ddof=1)),
                                   subject_vector=sub.tolist(), seed_means=val.mean(axis=1).tolist(),
                                   seed_sd=float(val.mean(axis=1).std(ddof=1)) if len(seeds)>1 else None)
    report["git_sha"], report["split_hash"], report["cache_sha256"] = identity
    if tuple(seeds) == SEEDS and mode == "controls":
        report["comparisons"] = comparisons(vectors, PAIRS)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--mode", choices=["controls", "joint", "libeer"], default="controls")
    p.add_argument("--seeds", choices=["1", "3", "5"], default="5")
    p.add_argument("--sessions", choices=["1", "1,2,3"], default="1")
    p.add_argument("--remote", action="store_true", help="recheck remote assets also for screening. Mandatory for five seeds")
    args = p.parse_args()
    report = analyze(args.root, args.mode, SEEDS[:int(args.seeds)], args.sessions, args.remote)
    out = args.root / f"summary-{args.mode}-{args.sessions}-{args.seeds}.json"
    dump(out, report)
    print(report["status"], out)
