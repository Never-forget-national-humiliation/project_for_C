#!/usr/bin/env bash
# ============================================================
# 基线 2：EmT（SEED 跨被试 LOSO）
#
# 注意：
#   * 首次运行会做全量预处理（7 频段滤波 + 滑窗 + rPSD），CPU 密集，约 1-2 小时
#   * 预处理结果缓存在 $WORK_DIR/data_processed，第二次直接复用
#   * 必须在 classification/ 目录内运行（相对导入）
#   * 必须 CUDA，无卡模式跑不了
#
# 用法：
#   bash code/experiments/run_emt_seed.sh
#   DATA_ROOT=/root/autodl-tmp WORK_DIR=/root/autodl-tmp/work bash code/experiments/run_emt_seed.sh
# ============================================================
set -eu

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
WORK_DIR="${WORK_DIR:-$DATA_ROOT/work}"
SEED="${SEED:-2022}"
LOG_DIR="$ROOT/logs/emt"
mkdir -p "$LOG_DIR" "$WORK_DIR/EmT"

cd "$ROOT/code/baselines/EmT/classification"

python -u main-SEED.py \
    --data-path "$DATA_ROOT/SEED/Preprocessed_EEG" \
    --ROOT "$WORK_DIR/EmT" \
    --dataset SEED \
    --num-class 3 \
    --data-format rPSD \
    --max-epoch 10 \
    --batch-size 64 \
    --random-seed "$SEED" \
    2>&1 | tee "$LOG_DIR/emt_loso_seed${SEED}_$(date +%Y%m%d_%H%M).log"

echo ""
echo "日志已保存到 $LOG_DIR"
echo "预处理缓存：$WORK_DIR/EmT/data_processed"

