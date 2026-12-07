#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 LibEER 训练日志中解析每折结果，生成 metrics.json（供论文箱线图/表格使用）。

用法：
    python scripts/parse_libeer_log.py <日志文件> [--out results/xxx/metrics.json]

说明：
    LibEER 每个 LOSO 折会打印：
        train indexes:[...], test indexes:[0]
        best_test_acc: 0.47
        best_test_macro-f1: 0.41
    本脚本把 (test_index, acc, f1) 提取出来，输出统一格式的 metrics.json。
"""
import argparse
import json
import os
import re
import statistics
import sys

# 去掉 ANSI 颜色码
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

RE_TEST_IDX = re.compile(r"test indexes:\s*\[([0-9,\s]*)\]")
RE_ACC = re.compile(r"best_test_acc:\s*([0-9.]+)")
RE_F1 = re.compile(r"best_test_macro-f1:\s*([0-9.]+)")


def parse(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    # 进度条用 \r 刷新，统一成换行
    raw = raw.replace("\r", "\n")
    lines = raw.split("\n")

    folds = []
    cur_idx = None
    cur_acc = None
    cur_f1 = None

    for line in lines:
        line = ANSI.sub("", line)

        m = RE_TEST_IDX.search(line)
        if m:
            # 新区开始：如果上一折已收齐，先保存
            if cur_acc is not None or cur_f1 is not None:
                folds.append({"subject_index": cur_idx, "acc": cur_acc, "macro_f1": cur_f1})
                cur_acc = cur_f1 = None
            parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
            cur_idx = int(parts[0]) + 1 if parts else None  # 转成 1-based 被试编号
            continue

        m = RE_ACC.search(line)
        if m:
            cur_acc = float(m.group(1))
            continue

        m = RE_F1.search(line)
        if m:
            cur_f1 = float(m.group(1))

    if cur_acc is not None or cur_f1 is not None:
        folds.append({"subject_index": cur_idx, "acc": cur_acc, "macro_f1": cur_f1})

    # 去重（同一折可能因 best 更新而重复打印，保留最后一条）
    dedup = {}
    for f in folds:
        key = f["subject_index"] if f["subject_index"] is not None else len(dedup)
        dedup[key] = f
    folds = [dedup[k] for k in sorted(dedup)]

    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", default=None, help="输出 metrics.json 路径")
    args = ap.parse_args()

    if not os.path.exists(args.log):
        print(f"[错误] 日志不存在: {args.log}")
        return 1

    folds = parse(args.log)
    if not folds:
        print("[错误] 没有解析到任何折结果（确认日志里有 best_test_acc）")
        return 1

    accs = [f["acc"] for f in folds if f["acc"] is not None]
    f1s = [f["macro_f1"] for f in folds if f["macro_f1"] is not None]

    metrics = {
        "source_log": os.path.abspath(args.log),
        "num_folds_found": len(folds),
        "per_subject": {
            str(f["subject_index"]): {"acc": f["acc"], "macro_f1": f["macro_f1"]}
            for f in folds
        },
        "mean_acc": round(statistics.mean(accs), 4) if accs else None,
        "std_acc": round(statistics.stdev(accs), 4) if len(accs) > 1 else None,
        "mean_f1": round(statistics.mean(f1s), 4) if f1s else None,
        "std_f1": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else None,
    }

    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"\n已保存: {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

