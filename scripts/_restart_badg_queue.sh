#!/usr/bin/env bash
# 一次性运维脚本：切换 BADG-Former 到 session 1 并重启阶段队列
# 单独执行，避免 pkill 自匹配
set -u

pkill -f "[q]ueue_badgformer_stages.sh" 2>/dev/null || true
pkill -f "[s]rc.training.train_loso" 2>/dev/null || true
sleep 3

cd /root/autodl-tmp/project_for_C/results/SEED_LOSO || exit 1
[ -d BADGFormer-ERM_seed2024 ] && mv BADGFormer-ERM_seed2024 BADGFormer-ERM30-allS_seed2024
[ -d BADGFormer-ERM80_seed2024 ] && mv BADGFormer-ERM80_seed2024 BADGFormer-ERM80-allS_seed2024
[ -d BADGFormer_seed2024 ] && rm -rf BADGFormer_seed2024
rm -rf BADGFormer-Reg_seed2024
echo "=== results/SEED_LOSO ==="
ls

cd /root/autodl-tmp/project_for_C || exit 1
nohup bash code/experiments/queue_badgformer_stages.sh > /tmp/queue_badg.log 2>&1 &
echo "队列已重启 PID=$!"
sleep 3
cat /tmp/queue_badg.log

