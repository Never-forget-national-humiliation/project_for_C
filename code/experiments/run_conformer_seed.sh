#!/usr/bin/env bash
# ============================================================
# 基线 4：EEG-Conformer（SEED，1 秒分段 5 折）
#
# 特殊处理：
#   该脚本顶部有两处硬编码 Windows 路径（数据目录 / 日志目录），
#   本脚本会复制一份到临时目录并替换为 $DATA_ROOT，**不改动原文件**。
#
# 前置条件：
#   需要 `SEED/Processed_trials_for_conformer_npy/`（30 个 npy，仅 session1）
#
# 用法：
#   bash code/experiments/run_conformer_seed.sh
# ============================================================
set -eu

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
LOG_DIR="$ROOT/logs/conformer"
TMP_DIR="$ROOT/logs/_run_tmp/conformer"
mkdir -p "$LOG_DIR" "$TMP_DIR"

SRC="$ROOT/code/baselines/EEG-Conformer/conformer_seed_1s_5fold.py"
RUN="$TMP_DIR/conformer_seed_1s_5fold.py"

# 复制并替换硬编码路径
python - "$SRC" "$RUN" "$DATA_ROOT" "$LOG_DIR" <<'EOF'
import sys, re
src, dst, data_root, log_dir = sys.argv[1:5]
s = open(src, encoding="utf-8").read()

# 数据目录
s = re.sub(r"self\.root\s*=\s*'[^']*Processed_trials_for_conformer_npy/'",
           f"self.root = '{data_root}/SEED/Processed_trials_for_conformer_npy/'", s)
# 日志目录
s = re.sub(r"log_dir\s*=\s*'[^']*'",
           f"log_dir = '{log_dir}/'", s)

open(dst, "w", encoding="utf-8").write(s)
print("已生成临时运行副本:", dst)
EOF

cd "$TMP_DIR"
python conformer_seed_1s_5fold.py 2>&1 | tee "$LOG_DIR/conformer_5fold_$(date +%Y%m%d_%H%M).log"

echo ""
echo "日志：$LOG_DIR"
echo "说明：默认从 results/checkpoint.json 断点续跑，中断后重跑本脚本即可继续"

