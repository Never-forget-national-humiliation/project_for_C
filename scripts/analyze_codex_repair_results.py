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
        --out results/_audit/historical_recheck.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path
from scipy.optimize import brentq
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
        m = json.loads(Path(p).read_text(encoding="utf-8"))
        if name.startswith("BADGFormer-codex_repair_seed"):
            cfg, seed = "default", int(name.rsplit("seed", 1)[1])
        else:
            mm = PAT.match(name)
            if not mm:
                print(f"[跳过] 未识别目录: {name}")
                continue
            cfg, seed = mm.group("cfg"), int(mm.group("seed"))
        if m.get("config", {}).get("debug") or m.get("kind") == "smoke":
            continue
        if set(m["per_subject"]) != set(SUBJECTS) or seed != m["seed"]:
            raise ValueError(f"Incomplete or mismatched historical data: {name}")
        groups[cfg][seed] = m
    return groups


def subject_vector(ms: dict, key: str) -> np.ndarray:
    """把同一 config 的多个 seed 在被试内平均 → (15,)"""
    arr = np.array(
        [[m["per_subject"][s][key] for s in SUBJECTS] for m in ms.values()],
        dtype=np.float64,
    )
    if key == "acc":
        n = 15 * len(str(next(iter(ms.values()))["config"]["sessions"]).split(","))
        counts = np.rint(arr * n)
        if np.max(np.abs(counts / n - arr)) > 0.000051:
            raise ValueError("Cannot recover integer trial counts from historical ACC")
        return counts.sum(0) / (len(ms) * n)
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


def paired_mde(n):
    """Approximate sensitivity under paired t assumptions, not Wilcoxon power."""
    critical = stats.t.ppf(.975, n-1)
    def power(d):
        dist = stats.nct(n-1, d*np.sqrt(n))
        return dist.sf(critical) + dist.cdf(-critical)
    return brentq(lambda d: power(d)-.8, 0., 5.)


def pair_stats(vec_a, vec_b):
    # Round numerical subtraction noise only. Do not round reported inputs to 4 d.p.
    d = np.round(np.asarray(vec_a) - np.asarray(vec_b), 14)
    sd = float(d.std(ddof=1))
    p = float(stats.wilcoxon(np.round(d, 12), zero_method="wilcox",
                            alternative="two-sided", method="approx").pvalue) if np.any(d) else 1.
    return dict(mean_diff=float(d.mean()), std_diff=sd, subject_differences=d.tolist(),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                wilcoxon_p=p, cohen_dz=float(d.mean()/sd) if sd > 1e-14 else None,
                bootstrap_ci95=list(bootstrap_ci(d)), paired_t_mde_80=paired_mde(len(d))*sd)


def comparisons(vectors, pairs):
    result = {}
    for key in ("acc", "macro_f1"):
        values = [pair_stats(vectors[a][key], vectors[b][key]) for a, b in pairs]
        for (a, b), data, adjusted in zip(pairs, values, holm([v["wilcoxon_p"] for v in values])):
            data["holm_p"] = adjusted
            result.setdefault(f"{a}-{b}", {})[key] = data
    return result


def recheck_summary(path):
    """Bounded reconstruction, not recovery of missing predictions or full-precision F1."""
    old = json.loads(Path(path).read_text(encoding="utf-8"))["configs"]
    vectors = {}
    for name in sorted({c for pair in PLANNED_PAIRS for c in pair}):
        data = old[name]
        if data["seeds"] != list(range(2024, 2029)):
            raise ValueError("Historical seed set mismatch")
        acc = np.asarray(data["subject_vec_acc"])
        counts = np.rint(acc * 75)
        if len(acc) != 15 or np.max(abs(counts/75-acc)) > .000101:
            raise ValueError("Incompatible historical trial counts")
        vectors[name] = dict(acc=(counts/75).tolist(), macro_f1=data["subject_vec_f1"],
                             sd_seed_acc=float(np.std(data["per_seed_acc"], ddof=1)),
                             sd_seed_f1=float(np.std(data["per_seed_f1"], ddof=1)))
    return dict(source=Path(path).name, status="historical_summary_only",
                limitations="ACC reconstructed at 75 trials per subject, F1 and seed SD from rounded vectors. "
                            "Wilcoxon normal approximation. MDE paired t approximation, alpha .05.",
                vectors=vectors, comparisons=comparisons(vectors, PLANNED_PAIRS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/SEED_LOSO")
    ap.add_argument("--out", default="results/_audit/historical_recheck.json")
    ap.add_argument("--summary", help="Historical summary JSON only")
    args = ap.parse_args()

    if args.summary:
        if Path(args.out).resolve() == Path(args.summary).resolve():
            ap.error("Do not overwrite historical evidence")
        data = recheck_summary(args.summary)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for key, pair in data["comparisons"].items():
            print(key, *(pair["acc"][k] for k in ("wins", "losses", "ties")))
        return
    groups = load_groups(args.root)
    if any(sorted(groups[c]) != list(range(2024, 2029)) for pair in PLANNED_PAIRS for c in pair):
        ap.error("All six comparisons require R0-R4 and all five seeds. For old JSON use --summary")
    out = {"configs": {}, "comparisons": {}}

    for cfg in sorted(groups):
        seeds = sorted(groups[cfg])
        ms = groups[cfg]
        acc_s = subject_vector(ms, "acc")
        f1_s = subject_vector(ms, "macro_f1")
        out["configs"][cfg] = {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "sd_seed_acc": float(np.std([ms[s]["mean_acc"] for s in seeds], ddof=1)) if len(seeds)>1 else None,
            "sd_seed_f1": float(np.std([ms[s]["mean_f1"] for s in seeds], ddof=1)) if len(seeds)>1 else None,
            "per_seed_acc": [ms[s]["mean_acc"] for s in seeds],
            "per_seed_f1": [ms[s]["mean_f1"] for s in seeds],
            "subject_mean_acc": round(float(acc_s.mean()), 4),
            "subject_std_acc": round(float(acc_s.std(ddof=1)), 4),
            "subject_mean_f1": round(float(f1_s.mean()), 4),
            "subject_std_f1": round(float(f1_s.std(ddof=1)), 4),
            "subject_vec_acc": acc_s.tolist(),
            "subject_vec_f1": f1_s.tolist(),
        }

    vectors = {c: {key: subject_vector(ms, key) for key in ("acc", "macro_f1")}
               for c, ms in groups.items()}
    out["comparisons"] = comparisons(vectors, PLANNED_PAIRS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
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
