#!/usr/bin/env bash
# ============================================================
# BADG-Former · SEED · R0–R3 单因素消融队列
#
# 依据：docs/project_plan_2026-12-06.md「核心配置」
#   R0 无图、频段共享 Transformer、频段等权融合
#   R1 = R0 + 逐频段动态图
#   R2 = R1 + 可学习图稀疏化
#   R3 = R2 + 图时序约束
#
# 单因素原则：相邻两档只改一个开关，其余（数据/划分/epoch/batch/seed/
# 融合方式/评估器/内部验证）完全一致。全部用 --band-fusion mean，
# 这样 R1 相对 R0 只增加"图"，不会混入门控融合的贡献。
# 每折从源被试里轮换留 1 个做内部验证，按 val macro-F1 选 epoch，
# 目标被试不参与训练与选模型（protocol_v2）。
#
# R2 用**硬 top-k** 而不是 ℓ2,1：见 CHANGELOG 2026-12-8-22:10 与
# questions.md Q1，ℓ2,1 在 logits/概率上都推向均匀，不能产生稀疏。
# 若要跑软惩罚对照组，另用 --sparse-mode {entropy,topk_tail}。
#
# 用法（服务器，GPU 空闲时）：
#   nohup bash code/experiments/queue_badgformer_R0_R3.sh \
#       > logs/badgformer/queue_R0_R3.log 2>&1 &
#
# 已有 metrics.json 的档位会自动跳过，可安全重跑。
# ============================================================
set -u

LOCK_FILE="/tmp/queue_badgformer_R0_R3.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] 队列已在运行，退出"
    exit 0
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

EPOCHS="${EPOCHS:-60}"
SEED="${SEED:-2024}"
BATCH="${BATCH:-16}"
K="${TOPK:-10}"
L_TEMPORAL="${L_TEMPORAL:-1e-3}"
VAL_SUBJECTS="${VAL_SUBJECTS:-1}"
LOG_DIR="$ROOT/logs/badgformer"
mkdir -p "$LOG_DIR"

run_stage() {
    local name="$1"; shift
    local out="$ROOT/results/SEED_LOSO/BADGFormer-${name}_seed${SEED}"

    if [ -f "$out/metrics.json" ]; then
        echo "[$(date '+%F %T')] 跳过 ${name}（已有 metrics.json）"
        return 0
    fi
    echo "[$(date '+%F %T')] 开始 ${name}"
    OUT="$out" EPOCHS="$EPOCHS" BATCH="$BATCH" SEED="$SEED" \
        bash code/experiments/run_badgformer_seed.sh "$@" \
        > "$LOG_DIR/${name}_seed${SEED}.log" 2>&1
    local rc=$?
    # 注意：脚本尾部若因行尾/环境问题返回非 0，但 metrics.json 已写出，
    # 说明训练本身完成，只告警不中断队列（CRLF 事故见 CHANGELOG 2026-12-9-10:52）。
    if [ -f "$out/metrics.json" ]; then
        [ $rc -ne 0 ] && echo "[$(date '+%F %T')] 警告：${name} 退出码 $rc，但 metrics.json 已生成，继续"
        echo "[$(date '+%F %T')] 完成 ${name} → $out"
        return 0
    fi
    if [ $rc -ne 0 ]; then
        echo "[$(date '+%F %T')] ${name} 失败，rc=$rc，见 $LOG_DIR/${name}_seed${SEED}.log"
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

# R3：加图时序约束
run_stage "R3" --graph-topk "$K" --lambda-temporal "$L_TEMPORAL" "${COMMON[@]}" || exit 1

echo "[$(date '+%F %T')] R0–R3 全部结束"
echo "结果目录：$ROOT/results/SEED_LOSO/BADGFormer-R{0,1,2,3}_seed${SEED}"
