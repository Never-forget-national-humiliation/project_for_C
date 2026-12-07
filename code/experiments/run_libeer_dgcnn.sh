#!/usr/bin/env bash
# ============================================================
# 基线 1：LibEER - DGCNN（SEED 跨被试 LOSO）
#
# 用途：第一个能跑通的基线，用来验证「数据 + 环境 + 协议」全链路
# 预计耗时：单卡 4090 约 20-40 分钟（含首次预处理）
#
# 用法：
#   bash code/experiments/run_libeer_dgcnn.sh
#   DATA_ROOT=/root/autodl-tmp SEED=2024 bash code/experiments/run_libeer_dgcnn.sh
# ============================================================
set -eu

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
SEED="${SEED:-2024}"
LOG_DIR="$ROOT/logs/libeer"
mkdir -p "$LOG_DIR"

# 激活 LibEER 专用环境
# 注意：不要用 $(conda info --base)，它的输出可能混入 RequestsDependencyWarning，
#       导致路径被污染、activate 静默失败（已踩过）
CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate eeg_libeer
    echo "已激活环境: $(python -c 'import sys; print(sys.prefix)')"
    python -c "import torch; print('torch', torch.__version__)" 2>/dev/null \
        || { echo "[错误] eeg_libeer 环境里没有 torch，先运行："; \
             echo "  /root/miniconda3/envs/eeg_libeer/bin/python -m pip install torch==1.13.0 -i https://pypi.tuna.tsinghua.edu.cn/simple"; \
             exit 1; }
else
    echo "[警告] 找不到 $CONDA_BASE/etc/profile.d/conda.sh，假定当前 python 即 eeg_libeer 环境"
fi

# ⚠️ 入口脚本在嵌套的 LibEER/LibEER/ 目录里（models/、config/、data_utils/ 都在这一层）
cd "$ROOT/code/baselines/LibEER/LibEER"

# ⚠️ 数据参数语义（容易踩坑）：
#   -dataset seed_raw      → 读 $dataset_path/Preprocessed_EEG（原始 .mat），自己算 DE+LDS
#   -dataset seed_de_lds   → 读 $dataset_path/ExtractedFeatures（官方特征，需另外下载）
#   dataset_path 必须是 SEED 根目录（其下有 Preprocessed_EEG / ExtractedFeatures）
LOG_FILE="$LOG_DIR/dgcnn_loso_seed${SEED}_$(date +%Y%m%d_%H%M).log"

python DGCNN_train.py \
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
    2>&1 | tee "$LOG_FILE"

# 论文出图需要：把每折结果解析成统一 metrics.json（否则事后只能翻日志）
echo ""
echo "===== 解析每折结果 ====="
python "$ROOT/scripts/parse_libeer_log.py" "$LOG_FILE" \
    --out "$ROOT/results/SEED_LOSO/LibEER-DGCNN_seed${SEED}/metrics.json" \
    || echo "[警告] 日志解析失败，需手动检查"

echo ""
echo "日志已保存到 $LOG_DIR"

