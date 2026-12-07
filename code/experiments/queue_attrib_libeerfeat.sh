#!/usr/bin/env bash
# 归因实验：用 LibEER 导出的 DE_LDS 特征训练同一个 DGCNNBand
set -u
LOCK_FILE="/tmp/queue_attrib.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

FEAT="/root/autodl-tmp/SEED/cache/libeer_de_lds_s1.npz"
echo "[$(date '+%F %T')] 等待特征导出完成..."
while [ ! -f "$FEAT" ]; do sleep 30; done
echo "[$(date '+%F %T')] 特征已就绪，等待训练空闲..."
while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do sleep 60; done

echo "[$(date '+%F %T')] 开始 DGCNNBand-LibEERFeat"
OUT="$ROOT/results/SEED_LOSO/DGCNNBand-LibEERFeat_seed2024" \
CACHE="$FEAT" SEG_LEN=1 EPOCHS=15 BATCH=128 SESSIONS=1 \
MODEL=dgcnn_band DROPOUT=0.5 GSTRIDE=1 SMOOTH=0 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/dgcnn_band_libeerfeat.log 2>&1

echo "[$(date '+%F %T')] DGCNNBand-LibEERFeat 完成"

