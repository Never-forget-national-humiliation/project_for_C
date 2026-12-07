#!/usr/bin/env bash
# ============================================================
# LibEER 通用基线运行脚本（SEED · LOSO · seed_raw）
#
# 用法：
#   bash code/experiments/run_libeer_baseline.sh RGNN
#   bash code/experiments/run_libeer_baseline.sh TSception
#   bash code/experiments/run_libeer_baseline.sh EEGNet
#   bash code/experiments/run_libeer_baseline.sh svm
#
# 说明：
#   - 自动激活 eeg_libeer 环境
#   - 统一参数：LOSO / seed_raw / de_lds / 80 epochs / seed 2024
#   - 结束后自动解析日志生成 metrics.json（论文出图用）
# ============================================================
set -eu

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
    echo "用法: bash $0 <DGCNN|RGNN|TSception|EEGNet|svm|ACRNN|BiDANN|GCBNet|...>"
    exit 1
fi

# AutoDL 非交互 SSH 下 conda 可能未初始化
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
SEED="${SEED:-2024}"
LOG_DIR="$ROOT/logs/libeer"
mkdir -p "$LOG_DIR"

CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate eeg_libeer
fi

ENTRY="$ROOT/code/baselines/LibEER/LibEER/${MODEL}_train.py"
if [ ! -f "$ENTRY" ]; then
    echo "[错误] 找不到入口: $ENTRY"
    exit 1
fi

cd "$ROOT/code/baselines/LibEER/LibEER"

LOG_FILE="$LOG_DIR/${MODEL}_loso_seed${SEED}_$(date +%Y%m%d_%H%M).log"
OUT_DIR="$ROOT/results/SEED_LOSO/LibEER-${MODEL}_seed${SEED}"
echo "===== 开始 $MODEL · SEED LOSO · seed $SEED ====="
echo "日志: $LOG_FILE"

# TSception / EEGNet 需要原始时间序列（而非 DE 特征），用 -only_seg 保留 1 秒原始分段
EXTRA=""
case "$MODEL" in
    TSception|EEGNet) EXTRA="-only_seg" ;;
esac

python "${MODEL}_train.py" \
    -metrics 'acc' 'macro-f1' \
    -metric_choose 'macro-f1' \
    -setting seed_sub_independent_leave_one_out_setting \
    -dataset_path "$DATA_ROOT/SEED" \
    -dataset seed_raw \
    -feature_type de_lds \
    -batch_size 32 \
    -seed "$SEED" \
    -epochs 80 \
    -onehot \
    $EXTRA \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "===== 解析每折结果（$MODEL）====="
python "$ROOT/scripts/parse_libeer_log.py" "$LOG_FILE" --out "$OUT_DIR/metrics.json" \
    || echo "[警告] 日志解析失败，需手动检查"
echo "===== $MODEL 完成 ====="

