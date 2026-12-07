#!/usr/bin/env bash
# ============================================================
# 多裁剪重复采样实验（解决"每 trial 一个样本"导致的样本不足）
#
#   A1: crop=0.2, repeat=4, d_model=64, dropout=0.2, 40 ep
#   A2: crop=0.3, repeat=3, d_model=64, dropout=0.3, 40 ep
# ============================================================
set -u
LOCK_FILE="/tmp/queue_badg_aug_sweep.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

run() {
    local name=$1 crop=$2 rep=$3 dm=$4 do=$5 ep=$6
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}_seed2024"
    [ -f "$out/metrics.json" ] && { echo "跳过 $name"; return 0; }
    echo "[$(date '+%F %T')] 开始 $name"
    OUT="$out" EPOCHS="$ep" BATCH=16 SESSIONS=1 \
    D_MODEL="$dm" DROPOUT="$do" WD=1e-4 LS=0.05 CROP="$crop" REPEAT="$rep" \
    L_SUPCON=0 L_PROTO=0 L_SPARSE=0 L_TEMPORAL=0 \
        bash code/experiments/run_badgformer_seed.sh > "/tmp/badg_${name}.log" 2>&1
    echo "[$(date '+%F %T')] 完成 $name"
}

run "A1" 0.2 4 64 0.2 40
run "A2" 0.3 3 64 0.3 40

echo "[$(date '+%F %T')] 增强扫描结束"

