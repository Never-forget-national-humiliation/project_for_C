#!/usr/bin/env bash
# ============================================================
# BADG-Former · SEED · codex_repair 修复缓存下的 R0–R3 重训队列
#
# 背景：
#   codex_repair 修复了 DE 缓存截断（185→265 窗 padding+mask），
#   旧 results/SEED_LOSO/BADGFormer-R*_seed2024 均基于截断缓存，需重生成。
#
# 配置与已登记的 R0–R3 实验完全一致（logs/exp_20261209_badgformer_R0_R3.md）：
#   EPOCHS=60 SEED=2024 BATCH=16 SESSIONS=1 VAL_SUBJECTS=1
#   COMMON: --band-fusion mean --crop-ratio 1.0 --repeat 1
#   R0 --no-graph / R1 默认 / R2 --graph-topk 10 / R3 + --lambda-temporal 1e-3
#
# 输出目录带 -codex_repair 后缀，不与旧的截断版结果混淆：
#   results/SEED_LOSO/BADGFormer-{R0,R1,R2,R3}-codex_repair_seed2024
#
# 启动前会等待当前正式训练 PID（/tmp/badgformer_codex_repair.pid）退出。
# 已有 metrics.json 的档位自动跳过，可安全重跑。
# ============================================================
set -u

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

EPOCHS="${EPOCHS:-60}"
SEED="${SEED:-2024}"
BATCH="${BATCH:-16}"
K="${TOPK:-10}"
L_TEMPORAL="${L_TEMPORAL:-1e-3}"
VAL_SUBJECTS="${VAL_SUBJECTS:-1}"
LOG_DIR="$ROOT/logs/badgformer"
mkdir -p "$LOG_DIR"

# 等待当前正式训练结束
PID_FILE="/tmp/badgformer_codex_repair.pid"
if [ -f "$PID_FILE" ]; then
    wait_pid="$(cat "$PID_FILE")"
    if kill -0 "$wait_pid" 2>/dev/null; then
        echo "[$(date '+%F %T')] 等待当前训练 PID=$wait_pid 结束..."
        while kill -0 "$wait_pid" 2>/dev/null; do sleep 20; done
    fi
fi
echo "[$(date '+%F %T')] 当前训练已结束，开始 R0–R3 codex_repair 重训队列"

run_stage() {
    local name="$1"; shift
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}-codex_repair_seed${SEED}"

    if [ -f "$out/metrics.json" ]; then
        echo "[$(date '+%F %T')] 跳过 ${name}（已有 metrics.json）"
        return 0
    fi
    echo "[$(date '+%F %T')] 开始 ${name}"
    OUT="$out" EPOCHS="$EPOCHS" BATCH="$BATCH" SEED="$SEED" \
        DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}" \
        bash code/experiments/run_badgformer_seed.sh --val-subjects "$VAL_SUBJECTS" "$@" \
        > "$LOG_DIR/${name}-codex_repair_seed${SEED}.log" 2>&1
    local rc=$?
    if [ -f "$out/metrics.json" ]; then
        [ $rc -ne 0 ] && echo "[$(date '+%F %T')] 警告：${name} 退出码 $rc，但 metrics.json 已生成，继续"
        echo "[$(date '+%F %T')] 完成 ${name} → $out"
        return 0
    fi
    if [ $rc -ne 0 ]; then
        echo "[$(date '+%F %T')] ${name} 失败，rc=$rc，见 $LOG_DIR/${name}-codex_repair_seed${SEED}.log"
        return $rc
    fi
    echo "[$(date '+%F %T')] 完成 ${name} → $out"
}

COMMON=(--band-fusion mean --crop-ratio 1.0 --repeat 1)

# R0：无图 + 等权融合
run_stage "R0" --no-graph "${COMMON[@]}" || exit 1

# R1：加逐频段动态图（不稀疏、无时序约束）
run_stage "R1" "${COMMON[@]}" || exit 1

# R2：加硬 top-k 稀疏（k 可调，默认 10）
run_stage "R2" --graph-topk "$K" "${COMMON[@]}" || exit 1

# R3：加图时序约束（λ=1e-3，与旧登记配置一致）
run_stage "R3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" "${COMMON[@]}" || exit 1

echo "[$(date '+%F %T')] R0–R3 codex_repair 重训队列全部结束"
echo "结果目录：$ROOT/results/SEED_LOSO/BADGFormer-R{0,1,2,3}-codex_repair_seed${SEED}"
