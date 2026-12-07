#!/usr/bin/env bash
# 等所有 SEG 任务结束后，跑 K=1（单窗口）版本，与 DGCNN 的样本定义完全对齐
set -u
LOCK_FILE="/tmp/queue_seg1.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then echo "已在运行"; exit 0; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] 等待现有 SEG 任务结束..."
while pgrep -f "[t]rain_loso_seg" >/dev/null 2>&1; do
    sleep 60
done

echo "[$(date '+%F %T')] 开始 SEG1（单窗口，约 3.9 万训练样本）"
OUT="$ROOT/results/SEED_LOSO/BADGFormer-SEG1_seed2024" \
SEG_LEN=1 EPOCHS=15 BATCH=128 SESSIONS=1 \
D_MODEL=64 DROPOUT=0.2 GSTRIDE=1 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/badg_SEG1.log 2>&1

echo "[$(date '+%F %T')] SEG1 完成"

