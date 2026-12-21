#!/usr/bin/env bash
# ============================================================
# BADG-Former · SEED · LOSO 训练脚本
#
# 用法：
#   bash code/experiments/run_badgformer_seed.sh            # 正式训练
#   bash code/experiments/run_badgformer_seed.sh --debug    # 2 被试 1 epoch，验证代码
#
# 说明：主环境（torch 2.1），不要用 eeg_libeer
# ============================================================
set -euo pipefail

if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
SEED="${SEED:-2024}"
EPOCHS="${EPOCHS:-60}"
BATCH="${BATCH:-16}"
OUT="${OUT:-$ROOT/results/SEED_LOSO/BADGFormer_seed${SEED}}"
LOG_DIR="$ROOT/logs/badgformer"
mkdir -p "$LOG_DIR"
smoke=0
for item in "$@"; do
    if [[ "$item" == "--debug" ]]; then
        smoke=1
        OUT="$ROOT/results/_smoke/custom-$(date +%Y%m%d%H%M%S)"
    fi
done

cd "$ROOT"

LOG_FILE="$LOG_DIR/badgformer_loso_seed${SEED}_$(date +%Y%m%d_%H%M).log"

CACHE_ARGS=()
if [ "${FORCE_CACHE:-0}" = "1" ]; then
    CACHE_ARGS+=(--force-cache)
fi

PYTHONPATH="$ROOT/code" python -u -m src.training.train_loso \
    --view full \
    --data-root "$DATA_ROOT" \
    --out "$OUT" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH" \
    --seed "$SEED" \
    --sessions "${SESSIONS:-1}" \
    --d-model "${D_MODEL:-64}" \
    --dropout "${DROPOUT:-0.2}" \
    --weight-decay "${WD:-1e-4}" \
    --label-smoothing "${LS:-0.0}" \
    --crop-ratio "${CROP:-1.0}" \
    --repeat "${REPEAT:-1}" \
    --lambda-supcon "${L_SUPCON:-0.0}" \
    --lambda-proto "${L_PROTO:-0.0}" \
    --lambda-sparse "${L_SPARSE:-0.0}" \
    --lambda-temporal "${L_TEMPORAL:-0.0}" \
    "${CACHE_ARGS[@]}" \
    "$@" \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "日志: $LOG_FILE"
echo "结果: $OUT"

if [[ "$smoke" == 0 ]]; then
    python scripts/archive_experiment.py publish "$OUT"
fi
