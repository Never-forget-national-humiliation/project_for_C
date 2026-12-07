#!/usr/bin/env bash
# 等待当前 SEG 任务结束后，用"展平通道分支"版模型跑 seg_len=4
set -u
LOCK_FILE="/tmp/queue_seg_flat.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] 等待现有 SEG 任务结束..."
while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do
    sleep 60
done
echo "[$(date '+%F %T')] 开始 SEG4F（展平通道分支）"

OUT="$ROOT/results/SEED_LOSO/BADGFormer-SEG4F_seed2024" \
SEG_LEN=4 EPOCHS=30 BATCH=64 SESSIONS=1 \
D_MODEL=64 DROPOUT=0.2 GSTRIDE=2 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/badg_SEG4F.log 2>&1

echo "[$(date '+%F %T')] SEG4F 完成"

