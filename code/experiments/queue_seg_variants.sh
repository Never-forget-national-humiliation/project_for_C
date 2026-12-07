#!/usr/bin/env bash
# SEG 变体扫描：更短的片段 -> 更多训练样本
#   K4: seg_len=4, 30 ep  (~9.6k 训练片段)
#   K8: seg_len=8, 30 ep  (~4.8k 训练片段)
set -u
LOCK_FILE="/tmp/queue_seg_variants.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

run() {
    local name=$1 k=$2 ep=$3
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}_seed2024"
    [ -f "$out/metrics.json" ] && { echo "跳过 $name"; return 0; }
    echo "[$(date '+%F %T')] 开始 $name (seg_len=$k)"
    OUT="$out" SEG_LEN="$k" EPOCHS="$ep" BATCH=64 SESSIONS=1 \
        D_MODEL=64 DROPOUT=0.2 GSTRIDE=2 \
        bash code/experiments/run_badgformer_seg.sh > "/tmp/badg_${name}.log" 2>&1
    echo "[$(date '+%F %T')] 完成 $name"
}

run "SEG4" 4 30
run "SEG8" 8 30

echo "[$(date '+%F %T')] SEG 变体扫描结束"

