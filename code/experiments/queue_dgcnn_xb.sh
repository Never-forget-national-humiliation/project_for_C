#!/usr/bin/env bash
# DGCNNBand 改进版：节点特征用全部频段 + 40 epoch + 平滑
set -u
LOCK_FILE="/tmp/queue_dgcnn_xb.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do sleep 60; done

echo "[$(date '+%F %T')] 开始 DGCNNBand-XB（跨频段节点特征，40 ep）"
OUT="$ROOT/results/SEED_LOSO/DGCNNBand-XB_seed2024" \
SEG_LEN=1 EPOCHS=40 BATCH=64 SESSIONS=1 \
MODEL=dgcnn_band DROPOUT=0.5 GSTRIDE=1 SMOOTH=5 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/dgcnn_band_xb.log 2>&1

echo "[$(date '+%F %T')] DGCNNBand-XB 完成"

