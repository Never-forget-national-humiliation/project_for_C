#!/usr/bin/env bash
# 等现有 SEG 任务结束后，跑逐频段 DGCNN 骨架（K=1，窗口级）
set -u
LOCK_FILE="/tmp/queue_dgcnn_band.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] 等待现有 SEG 任务结束..."
while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do
    sleep 60
done

echo "[$(date '+%F %T')] 开始 DGCNNBand-K1"
OUT="$ROOT/results/SEED_LOSO/DGCNNBand-K1_seed2024" \
SEG_LEN=1 EPOCHS=15 BATCH=128 SESSIONS=1 \
MODEL=dgcnn_band DROPOUT=0.5 GSTRIDE=1 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/dgcnn_band_k1.log 2>&1

echo "[$(date '+%F %T')] DGCNNBand-K1 完成"

