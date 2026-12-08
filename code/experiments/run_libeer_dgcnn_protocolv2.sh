#!/usr/bin/env bash
# ============================================================
# LibEER DGCNN · strict source-only LOSO（Codex protocol_v2）
#
# 与 run_libeer_dgcnn.sh 的区别：
#   * 每个外层折从 14 个源被试中留 1 个作为内层验证
#   * 目标被试不参与训练、验证、checkpoint 选择
#   * 每个 fold 单独保存 checkpoint 与 test_predictions.npz
#   * 训练后同时生成 window-level 与 trial-level 指标
#
# 运行环境：使用数据盘上的 patched LibEER 副本，原基线目录不改。
# 用法：
#   bash code/experiments/run_libeer_dgcnn_protocolv2.sh
#   EPOCHS=1 bash code/experiments/run_libeer_dgcnn_protocolv2.sh   # 冒烟
# ============================================================
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
PATCHED_DIR="${PATCHED_DIR:-/root/autodl-tmp/work/LibEER_run}"
SEED="${SEED:-2024}"
EPOCHS="${EPOCHS:-80}"
SESSIONS="${SESSIONS:-1}"
PYTHON="${PYTHON:-/root/miniconda3/envs/eeg_libeer/bin/python}"

LOG_DIR="$ROOT/logs/libeer"
OUT_DIR="$ROOT/results/SEED_LOSO/LibEER-DGCNN_protocolv2_seed${SEED}"
mkdir -p "$LOG_DIR" "$OUT_DIR"

LOG_FILE="$LOG_DIR/dgcnn_loso_protocolv2_seed${SEED}_$(date +%Y%m%d_%H%M).log"

if [ ! -x "$PYTHON" ]; then
    echo "[错误] 找不到 LibEER Python: $PYTHON"
    exit 1
fi
if [ ! -f "$PATCHED_DIR/DGCNN_train.py" ]; then
    echo "[错误] 找不到 patched LibEER 副本: $PATCHED_DIR"
    exit 1
fi

echo "DATA_ROOT=$DATA_ROOT"
echo "PATCHED_DIR=$PATCHED_DIR"
echo "SESSIONS=$SESSIONS EPOCHS=$EPOCHS SEED=$SEED"
echo "LOG=$LOG_FILE"

cd "$PATCHED_DIR"

# 清掉同 setting 的旧 fold 目录，避免新旧 checkpoint 混在一起
rm -rf "result/DGCNN/seed_sub_independent_leave_one_out_val_setting"

"$PYTHON" DGCNN_train.py \
    -metrics 'acc' 'macro-f1' \
    -metric_choose 'macro-f1' \
    -setting seed_sub_independent_leave_one_out_val_setting \
    -dataset_path "$DATA_ROOT/SEED" \
    -dataset seed_raw \
    -feature_type de_lds \
    -sessions $SESSIONS \
    -batch_size 32 \
    -seed "$SEED" \
    -epochs "$EPOCHS" \
    -onehot \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "===== 解析 window-level 指标 ====="
"$PYTHON" "$ROOT/scripts/parse_libeer_log.py" "$LOG_FILE" \
    --out "$OUT_DIR/metrics.json" \
    || echo "[警告] window-level 日志解析失败"

echo ""
echo "===== 解析 trial-level 指标 ====="
"$PYTHON" "$ROOT/scripts/eval_libeer_trial_level.py" \
    --run-dir "$PATCHED_DIR/result/DGCNN/seed_sub_independent_leave_one_out_val_setting" \
    --out "$OUT_DIR/trial_metrics.json" \
    || echo "[警告] trial-level 解析失败"

echo ""
echo "日志: $LOG_FILE"
echo "结果: $OUT_DIR"
