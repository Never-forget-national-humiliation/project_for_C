#!/usr/bin/env bash
# 等现有任务结束后，跑 DGCNNBand + 时间平滑（近似 LDS），验证特征平滑是否是关键
set -u
LOCK_FILE="/tmp/queue_dgcnn_smooth.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] 等待现有训练任务结束..."
while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do
    sleep 60
done

echo "[$(date '+%F %T')] 开始 DGCNNBand-S5（平滑窗口=5）"
OUT="$ROOT/results/SEED_LOSO/DGCNNBand-S5_seed2024" \
SEG_LEN=1 EPOCHS=15 BATCH=128 SESSIONS=1 \
MODEL=dgcnn_band DROPOUT=0.5 GSTRIDE=1 SMOOTH=5 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/dgcnn_band_s5.log 2>&1

echo "[$(date '+%F %T')] DGCNNBand-S5 完成"

