#!/usr/bin/env bash
# ============================================================
# 基线 3：FreqDGT（SEED 跨被试）—— 与本方法最接近，必须对比
#
# ⚠️ 三个必须注意的点：
#   1. 真实入口是 main.py（README 里的 train_freqdgt.py 不存在）
#   2. --processed-data-path 必须显式传，且要与 --data-path 预处理输出一致，
#      否则 FileNotFoundError
#   3. --log-path / --results-path 默认写到别人项目的目录，必须覆盖
#
# 用法：
#   bash code/experiments/run_freqdgt_seed.sh
#   RUN_TWICE=0 bash code/experiments/run_freqdgt_seed.sh   # 只跑一遍 LOSO（省一半算力）
# ============================================================
set -eu

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
WORK_DIR="${WORK_DIR:-$DATA_ROOT/work}"
LOG_DIR="$ROOT/logs/freqdgt"
mkdir -p "$LOG_DIR" "$WORK_DIR/FreqDGT"

cd "$ROOT/code/baselines/FreqDGT"

# 预处理缓存目录：FreqDGT 实际把 pkl 写到仓库目录下（不受 --processed-data-path 控制），
# 必须指向真实位置，否则会 FileNotFoundError: sub0.pkl
PROCESSED="$ROOT/code/baselines/FreqDGT/data_processed/data_rPSD_SEED_NA"

python -u main.py \
    --data-path "$DATA_ROOT/SEED/Preprocessed_EEG" \
    --processed-data-path "$PROCESSED" \
    --log-path "$WORK_DIR/FreqDGT/logs" \
    --results-path "$WORK_DIR/FreqDGT/results" \
    --dataset SEED \
    --num-class 3 \
    --label-type NA \
    --data-format rPSD \
    --max-epoch 20 \
    --batch-size 128 \
    --random-seed 1234 \
    2>&1 | tee "$LOG_DIR/freqdgt_loso_$(date +%Y%m%d_%H%M).log"

echo ""
echo "日志：$LOG_DIR"
echo "结果：$WORK_DIR/FreqDGT/results"
echo ""
echo "⚠️ 若日志显示跑了 2 遍（run1/run2），说明 --run-twice 默认为 True，"
echo "   想省一半算力需改 code/baselines/FreqDGT/main.py 里对应逻辑（或忽略，两遍可当稳定性证据）"

