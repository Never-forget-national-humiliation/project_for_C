#!/usr/bin/env bash
# 一次性：删旧缓存（按试次 z-score）→ 重建 → 重跑 ERM80(session1)
set -u
cd /root/autodl-tmp/project_for_C || exit 1

# 旧结果改名留档（归一化有误的版本）
cd results/SEED_LOSO || exit 1
[ -d BADGFormer-ERM80_seed2024 ] && mv BADGFormer-ERM80_seed2024 BADGFormer-ERM80-zscore_seed2024
[ -d BADGFormer-Reg_seed2024 ] && mv BADGFormer-Reg_seed2024 BADGFormer-Reg-zscore_seed2024
[ -d BADGFormer-Full_seed2024 ] && mv BADGFormer-Full_seed2024 BADGFormer-Full-zscore_seed2024
cd /root/autodl-tmp/project_for_C || exit 1

rm -f /root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz
echo "旧缓存已删除，开始重建并训练..."
export OUT=/root/autodl-tmp/project_for_C/results/SEED_LOSO/BADGFormer-ERM80_seed2024
export EPOCHS=80 BATCH=16 SESSIONS=1
export L_SUPCON=0 L_PROTO=0 L_SPARSE=0 L_TEMPORAL=0
nohup bash code/experiments/run_badgformer_seed.sh > /tmp/badg_ERM80_fix.log 2>&1 &
echo "已启动 PID=$!"

