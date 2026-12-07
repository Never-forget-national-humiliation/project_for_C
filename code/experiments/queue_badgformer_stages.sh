#!/usr/bin/env bash
# ============================================================
# BADG-Former 分阶段实验队列（按 plan.md 的开发顺序）
#
#   Stage 1  ERM-80   纯 ERM，80 epoch（确认是否欠训练）
#   Stage 2  Reg-60   加图正则（稀疏 + 拓扑变化速率）
#   Stage 3  Full-60  再加 SupCon + 类原型对齐
#
# 用法（服务器）：
#   nohup bash code/experiments/queue_badgformer_stages.sh > /tmp/queue_badg.log 2>&1 &
# ============================================================
set -u

LOCK_FILE="/tmp/queue_badgformer_stages.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] 队列已在运行，退出"
    exit 0
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

run_stage() {
    local name="$1" epochs="$2" supcon="$3" proto="$4" sparse="$5" temporal="$6"
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}_seed2024"

    if [ -f "$out/metrics.json" ]; then
        echo "[$(date '+%F %T')] 跳过 $name（已有 metrics.json）"
        return 0
    fi
    echo "[$(date '+%F %T')] 开始 $name (epochs=$epochs)"
    OUT="$out" EPOCHS="$epochs" BATCH=16 \
    L_SUPCON="$supcon" L_PROTO="$proto" L_SPARSE="$sparse" L_TEMPORAL="$temporal" \
        bash code/experiments/run_badgformer_seed.sh > "/tmp/badg_${name}.log" 2>&1
    echo "[$(date '+%F %T')] 完成 $name"
}

run_stage "ERM80" 80 0.0 0.0 0.0 0.0
run_stage "Reg"   60 0.0 0.0 1e-3 1e-3
run_stage "Full"  60 0.1 0.1 1e-3 1e-3

echo "[$(date '+%F %T')] BADG-Former 全部阶段结束"

