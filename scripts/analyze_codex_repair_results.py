# -*- coding: utf-8 -*-
"""汇总 codex_repair 全部结果的多种子统计。

约定（docs/protocol_v2.md）：
- 统计单元是被试（n=15）；多种子先在被试内汇总（对每个被试求 seed 平均），
  再计算被试级配对差。
- 配对检验用 Wilcoxon signed-rank，多重比较用 Holm 校正。
- 同时报告：均值、被试级标准差、配对差均值、胜/负/平、效应量 d_z、95% bootstrap CI。

用法：
    PYTHONPATH=code python scripts/analyze_codex_repair_results.py \
        --root results/SEED_LOSO \
        --out docs/evidence/codex_repair_multiseed_stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats

PAT = re.compile(r"BADGFormer-(?P<cfg>.+?)-codex_repair_seed(?P<seed>\d+)$")

PLANNED_PAIRS = [
    ("R1", "R0"),
    ("R2", "R1"),
    ("R3", "R2"),
    ("R4", "R3"),
    ("R2", "R0"),
    ("R4", "R0"),
]

SUBJECTS = [str(i) for i in range(1, 16)]


def load_groups(root: str):
    groups = defaultdict(dict)  # cfg -> seed -> metrics
    for p in sorted(glob.glob(os.path.join(root, "*codex_repair*/metrics.json"))):
        name = os.path.basename(os.path.dirname(p))
        m = json.load(open(p, encoding="utf-8"))
        if name.startswith("BADGFormer-codex_repair_seed"):
            cfg, seed = "default", int(name.rsplit("seed", 1)[1])
        else:
            mm = PAT.match(name)
            if not mm:
                print(f"[跳过] 未识别目录: {name}")
                continue
            cfg, seed = mm.group("cfg"), int(mm.group("seed"))
        groups[cfg][seed] = m
    return groups


def subject_vector(ms: dict, key: str) -> np.ndarray:
    """把同一 config 的多个 seed 在被试内平均 → (15,)"""
    arr = np.array(
        [[m["per_subject"][s][key] for s in SUBJECTS] for m in ms.values()],
        dtype=np.float64,
    )
    return arr.mean(axis=0)


def bootstrap_ci(d: np.ndarray, n_boot: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def pair_stats(vec_a, vec_b):
    d = vec_a - vec_b
    nz = d[d != 0]
    if len(nz) >= 1:
        try:
            p = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        except ValueError:
            p = float("nan")
    else:
        p = float("nan")
    return {
        "mean_diff": round(float(d.mean()), 4),
        "std_diff": round(float(d.std(ddof=1)), 4),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
        "wilcoxon_p": None if np.isnan(p) else round(p, 6),
        "cohen_dz": None if d.std(ddof=1) == 0 else round(float(d.mean() / d.std(ddof=1)), 3),
        "bootstrap_ci95": [round(x, 4) for x in bootstrap_ci(d)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/SEED_LOSO")
    ap.add_argument("--out", default="docs/evidence/codex_repair_multiseed_stats.json")
    args = ap.parse_args()

    groups = load_groups(args.root)
    out = {"configs": {}, "comparisons": {}}

    for cfg in sorted(groups):
        seeds = sorted(groups[cfg])
        ms = groups[cfg]
        acc_s = subject_vector(ms, "acc")
        f1_s = subject_vector(ms, "macro_f1")
        out["configs"][cfg] = {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "per_seed_acc": [ms[s]["mean_acc"] for s in seeds],
            "per_seed_f1": [ms[s]["mean_f1"] for s in seeds],
            "subject_mean_acc": round(float(acc_s.mean()), 4),
            "subject_std_acc": round(float(acc_s.std(ddof=1)), 4),
            "subject_mean_f1": round(float(f1_s.mean()), 4),
            "subject_std_f1": round(float(f1_s.std(ddof=1)), 4),
            "subject_vec_acc": [round(float(x), 4) for x in acc_s],
            "subject_vec_f1": [round(float(x), 4) for x in f1_s],
        }

    # 只看 seed 集合相同的配置对（R0–R4 均为 5 seeds）
    raw = []
    for a, b in PLANNED_PAIRS:
        if a not in groups or b not in groups or sorted(groups[a]) != sorted(groups[b]):
            continue
        raw.append((a, b))
    pvals_acc = []
    pvals_f1 = []
    for a, b in raw:
        sa = pair_stats(subject_vector(groups[a], "acc"), subject_vector(groups[b], "acc"))
        sf = pair_stats(subject_vector(groups[a], "macro_f1"), subject_vector(groups[b], "macro_f1"))
        out["comparisons"].setdefault(f"{a}-{b}", {})["acc"] = sa
        out["comparisons"][f"{a}-{b}"]["macro_f1"] = sf
        pvals_acc.append(sa["wilcoxon_p"] if sa["wilcoxon_p"] is not None else 1.0)
        pvals_f1.append(sf["wilcoxon_p"] if sf["wilcoxon_p"] is not None else 1.0)
    for (a, b), pa, pf in zip(raw, holm(pvals_acc), holm(pvals_f1)):
        out["comparisons"][f"{a}-{b}"]["acc"]["holm_p"] = round(float(pa), 6)
        out["comparisons"][f"{a}-{b}"]["macro_f1"]["holm_p"] = round(float(pf), 6)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", args.out)

    # ---- 控制台摘要 ----
    print("\n=== config summary ===")
    for cfg, v in out["configs"].items():
        print(f"{cfg:12s} seeds={v['seeds']} | acc {v['subject_mean_acc']}±{v['subject_std_acc']} "
              f"| f1 {v['subject_mean_f1']}±{v['subject_std_f1']}")
    print("\n=== planned comparisons (R0-R4, 5 seeds, subject-level) ===")
    for k, v in out["comparisons"].items():
        a, f = v["acc"], v["macro_f1"]
        print(f"{k:6s} acc: {a['mean_diff']:+.4f} ({a['wins']}/{a['losses']}/{a['ties']}) "
              f"p={a['wilcoxon_p']} holm={a['holm_p']} dz={a['cohen_dz']} CI={a['bootstrap_ci95']}")
        print(f"       f1 : {f['mean_diff']:+.4f} ({f['wins']}/{f['losses']}/{f['ties']}) "
              f"p={f['wilcoxon_p']} holm={f['holm_p']} dz={f['cohen_dz']} CI={f['bootstrap_ci95']}")


if __name__ == "__main__":
    main()
