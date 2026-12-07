#!/usr/bin/env bash
# ============================================================
# BADG-Former 窗口级训练（SEED · LOSO · session 1）
#
# 用法：
#   bash code/experiments/run_badgformer_seg.sh --debug    # 2 被试 1 epoch 验证
#   SEG_LEN=16 EPOCHS=40 bash code/experiments/run_badgformer_seg.sh
# ============================================================
set -eu

if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
SEED="${SEED:-2024}"
SEG_LEN="${SEG_LEN:-16}"
EPOCHS="${EPOCHS:-40}"
BATCH="${BATCH:-64}"
OUT="${OUT:-$ROOT/results/SEED_LOSO/BADGFormer-SEG_seed${SEED}}"
LOG_DIR="$ROOT/logs/badgformer"
mkdir -p "$LOG_DIR" "$OUT"

cd "$ROOT"
LOG_FILE="$LOG_DIR/badgformer_seg_seed${SEED}_$(date +%Y%m%d_%H%M).log"

# 可选：使用外部导出的特征缓存
CACHE_ARG=""
if [ -n "${CACHE:-}" ]; then
    CACHE_ARG="--cache $CACHE"
fi

PYTHONPATH="$ROOT/code" python -u -m src.training.train_loso_seg \
    $CACHE_ARG \
    --data-root "$DATA_ROOT" \
    --out "$OUT" \
    --sessions "${SESSIONS:-1}" \
    --seg-len "$SEG_LEN" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH" \
    --seed "$SEED" \
    --d-model "${D_MODEL:-64}" \
    --dropout "${DROPOUT:-0.2}" \
    --weight-decay "${WD:-1e-4}" \
    --label-smoothing "${LS:-0.0}" \
    --graph-stride "${GSTRIDE:-2}" \
    --model "${MODEL:-badg}" \
    --smooth "${SMOOTH:-0}" \
    "$@" 2>&1 | tee "$LOG_FILE"

echo ""
echo "日志: $LOG_FILE"
echo "结果: $OUT"

