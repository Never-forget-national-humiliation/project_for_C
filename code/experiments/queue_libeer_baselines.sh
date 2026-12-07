#!/usr/bin/env bash
# ============================================================
# 等待当前 DGCNN 实验结束后，并行启动剩余 LibEER 基线
#
# 为什么并行：服务器 128 核 / 1 TB 内存，模型只占 583 MB 显存、
#             GPU 利用率仅 5%，瓶颈在 CPU 数据加载，因此并行吞吐更高。
#
# 用法（服务器上）：
#   cd /root/autodl-tmp/project_for_C
#   nohup bash code/experiments/queue_libeer_baselines.sh > /tmp/queue_baselines.log 2>&1 &
#
# 日志：/tmp/libeer_<MODEL>.log（各模型独立）
# 结果：results/SEED_LOSO/LibEER-<MODEL>_seed2024/metrics.json
# ============================================================
set -u

# 互斥锁：防止重复启动（pgrep 自匹配问题在这里彻底绕开）
LOCK_FILE="/tmp/queue_libeer_baselines.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] 队列已在运行，退出"
    exit 0
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

MODELS="${MODELS:-RGNN TSception EEGNet svm}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"

echo "[$(date '+%F %T')] 排队脚本启动，等待当前 DGCNN 结束..."
while pgrep -f "DGCNN_train.py" >/dev/null 2>&1; do
    sleep 60
done
echo "[$(date '+%F %T')] DGCNN 已结束，开始并行运行: $MODELS"

running=0
for m in $MODELS; do
    # 如果该模型已有完成的 metrics.json，跳过
    if [ -f "$ROOT/results/SEED_LOSO/LibEER-${m}_seed2024/metrics.json" ]; then
        echo "[$(date '+%F %T')] 跳过 $m（已有结果）"
        continue
    fi
    nohup bash code/experiments/run_libeer_baseline.sh "$m" \
        > "/tmp/libeer_${m}.log" 2>&1 &
    echo "[$(date '+%F %T')] 已启动 $m (PID $!)"
    running=$((running+1))
    if [ "$running" -ge "$MAX_PARALLEL" ]; then
        wait -n 2>/dev/null || true
        running=$((running-1))
    fi
    sleep 20   # 错开预处理峰值
done

wait
echo "[$(date '+%F %T')] 全部基线任务结束"

