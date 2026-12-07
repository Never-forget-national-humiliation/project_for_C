#!/usr/bin/env bash
# ============================================================
# BADG-Former 正则化扫描（解决过拟合：train acc 92% vs test 57%）
#
#   R1: d_model=64, dropout=0.4, wd=1e-2, ls=0.1, crop=0.8, 60 ep
#   R2: d_model=32, dropout=0.5, wd=1e-2, ls=0.1, crop=0.7, 60 ep
# ============================================================
set -u
LOCK_FILE="/tmp/queue_badg_reg_sweep.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

run() {
    local name=$1 dm=$2 do=$3 wd=$4 ls=$5 crop=$6 ep=$7
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}_seed2024"
    [ -f "$out/metrics.json" ] && { echo "跳过 $name"; return 0; }
    echo "[$(date '+%F %T')] 开始 $name"
    OUT="$out" EPOCHS="$ep" BATCH=16 SESSIONS=1 \
    D_MODEL="$dm" DROPOUT="$do" WD="$wd" LS="$ls" CROP="$crop" \
    L_SUPCON=0 L_PROTO=0 L_SPARSE=0 L_TEMPORAL=0 \
        bash code/experiments/run_badgformer_seed.sh > "/tmp/badg_${name}.log" 2>&1
    echo "[$(date '+%F %T')] 完成 $name"
}

run "R1" 64 0.4 1e-2 0.1 0.8 60
run "R2" 32 0.5 1e-2 0.1 0.7 60

echo "[$(date '+%F %T')] 正则扫描结束"

