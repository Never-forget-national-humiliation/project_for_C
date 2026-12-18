#!/usr/bin/env bash
# ============================================================
# BADG-Former · SEED · codex_repair 夜间补课队列（多 seed / R4 / λ 扫描 / epoch 预算 / 3-session）
#
# 目的：在 2026-12-19 14:00 前充分利用 4090，补齐 docs/results_summary.md
# 「仍然缺的结果」与 diagnosis_report 的 gate 要求（≥3 seeds 等）：
#   1) R0–R3 多 seed（2025/2026），与已完成 seed 2024 凑齐 3 seeds
#   2) R4 = R3 + 频段门控（experiment_matrix 规划档），3 seeds（2024/2025/2026）
#   3) 默认主配置 seed 2025/2026（与 BADGFormer-codex_repair_seed2024 对齐）
#   4) R3 λ 强度扫描 λ∈{1,10,100}，在修复版缓存上重跑（problems.md P2）
#   5) epoch 预算探测 E30 / E100（problems.md P12）
#   6) 全 3 session（sessions=1,2,3）鲁棒性：默认配置 3 seeds + R2/R3/R4 seed 2024
#   7) 额外 seeds 2027/2028：R0–R4 扩到 5 seeds（统计功效）
#   8) 全 3 session 的 R2/R3/R4 seeds 2025/2026（时间允许才跑）
#
# 停止条件：所有任务跑完，或到达 DEADLINE（默认 2026-12-19 13:00 北京时间）
# —— deadline 后不再启动新任务，保证 14:00 前收尾。
# 已有 metrics.json 的任务自动跳过；可安全重复运行。
# 日志：logs/badgformer/queue_codex_repair_multiseed.log（队列）
#       logs/badgformer/<outname>.log（每个任务）
# ============================================================
set -u

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
LOG_DIR="$ROOT/logs/badgformer"
mkdir -p "$LOG_DIR"

DEADLINE_STR="${DEADLINE:-2026-12-19 13:00:00}"
DEADLINE_TS=$(date -d "$DEADLINE_STR" +%s 2>/dev/null || echo 0)
BATCH="${BATCH:-16}"
K="${TOPK:-10}"
L_TEMPORAL="${L_TEMPORAL:-1e-3}"
VAL_SUBJECTS="${VAL_SUBJECTS:-1}"

# 等待前一个 R0–R3 队列（seed 2024）结束
PREV_PID_FILE="/tmp/badgformer_R0_R3_queue.pid"
if [ -f "$PREV_PID_FILE" ]; then
    prev="$(cat "$PREV_PID_FILE")"
    if kill -0 "$prev" 2>/dev/null; then
        echo "[$(date '+%F %T')] 等待前一个队列 PID=$prev 结束..."
        while kill -0 "$prev" 2>/dev/null; do sleep 20; done
    fi
fi
echo "[$(date '+%F %T')] 前序队列已结束；multiseed 补课队列开始（deadline: $DEADLINE_STR）"

FAILED=0

run_one() {
    # 用法：run_one <outname> <seed> <epochs> <sessions> [extra args...]
    local outname="$1" seed="$2" epochs="$3" sessions="$4"; shift 4
    local out="$ROOT/results/SEED_LOSO/${outname}"
    if [ -f "$out/metrics.json" ]; then
        echo "[$(date '+%F %T')] 跳过 ${outname}（已有 metrics.json）"
        return 0
    fi
    if [ "$DEADLINE_TS" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE_TS" ]; then
        echo "[$(date '+%F %T')] 已到 deadline，跳过 ${outname}"
        return 0
    fi
    echo "[$(date '+%F %T')] 开始 ${outname}（seed=$seed epochs=$epochs sessions=$sessions）"
    OUT="$out" EPOCHS="$epochs" SEED="$seed" BATCH="$BATCH" SESSIONS="$sessions" \
        DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}" \
        bash code/experiments/run_badgformer_seed.sh --val-subjects "$VAL_SUBJECTS" "$@" \
        > "$LOG_DIR/${outname}.log" 2>&1
    local rc=$?
    if [ -f "$out/metrics.json" ]; then
        [ $rc -ne 0 ] && echo "[$(date '+%F %T')] 警告：${outname} 退出码 $rc，但 metrics.json 已生成，继续"
        echo "[$(date '+%F %T')] 完成 ${outname}"
        return 0
    fi
    FAILED=$((FAILED+1))
    echo "[$(date '+%F %T')] 失败 ${outname} rc=$rc（见 $LOG_DIR/${outname}.log），继续后续任务"
    return 0
}

# ---- 1) R0–R3 多 seed（2025/2026）----
for S in 2025 2026; do
    run_one "BADGFormer-R0-codex_repair_seed${S}" "$S" 60 1 --no-graph --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R1-codex_repair_seed${S}" "$S" 60 1 --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R2-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R3-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion mean --crop-ratio 1.0 --repeat 1
done

# ---- 2) R4 = R3 + 频段门控 ----
for S in 2024 2025 2026; do
    run_one "BADGFormer-R4-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion gate --crop-ratio 1.0 --repeat 1
done

# ---- 3) 默认主配置 seed 2025/2026 ----
for S in 2025 2026; do
    run_one "BADGFormer-codex_repair_seed${S}" "$S" 60 1 --crop-ratio 1.0 --repeat 1
done

# ---- 4) R3 λ 强度扫描（修复版缓存，problems.md P2）----
for L in 1 10 100; do
    run_one "BADGFormer-R3-L${L}-codex_repair_seed2024" 2024 60 1 --graph-topk "$K" --lambda-temporal "$L" --band-fusion mean --crop-ratio 1.0 --repeat 1
done

# ---- 5) epoch 预算探测（problems.md P12）----
run_one "BADGFormer-E30-codex_repair_seed2024" 2024 30 1 --crop-ratio 1.0 --repeat 1
run_one "BADGFormer-E100-codex_repair_seed2024" 2024 100 1 --crop-ratio 1.0 --repeat 1

# ---- 6) 全 3 session 鲁棒性 ----
for S in 2024 2025 2026; do
    run_one "BADGFormer-sess123-codex_repair_seed${S}" "$S" 60 "1,2,3" --crop-ratio 1.0 --repeat 1
done
run_one "BADGFormer-R2-sess123-codex_repair_seed2024" 2024 60 "1,2,3" --graph-topk "$K" --band-fusion mean --crop-ratio 1.0 --repeat 1
run_one "BADGFormer-R3-sess123-codex_repair_seed2024" 2024 60 "1,2,3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion mean --crop-ratio 1.0 --repeat 1
run_one "BADGFormer-R4-sess123-codex_repair_seed2024" 2024 60 "1,2,3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion gate --crop-ratio 1.0 --repeat 1

# ---- 7) 额外 seeds 2027/2028：R0–R4 扩到 5 seeds ----
for S in 2027 2028; do
    run_one "BADGFormer-R0-codex_repair_seed${S}" "$S" 60 1 --no-graph --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R1-codex_repair_seed${S}" "$S" 60 1 --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R2-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R3-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R4-codex_repair_seed${S}" "$S" 60 1 --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion gate --crop-ratio 1.0 --repeat 1
done

# ---- 8) 全 3 session 的 R2/R3/R4 seeds 2025/2026（时间允许才跑）----
for S in 2025 2026; do
    run_one "BADGFormer-R2-sess123-codex_repair_seed${S}" "$S" 60 "1,2,3" --graph-topk "$K" --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R3-sess123-codex_repair_seed${S}" "$S" 60 "1,2,3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion mean --crop-ratio 1.0 --repeat 1
    run_one "BADGFormer-R4-sess123-codex_repair_seed${S}" "$S" 60 "1,2,3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" --band-fusion gate --crop-ratio 1.0 --repeat 1
done

echo "[$(date '+%F %T')] multiseed 补课队列结束（失败 $FAILED 个）"
