#!/usr/bin/env bash
# ============================================================
# 冒烟测试：不训练模型，只验证「环境 + 数据 + 代码」三者连通
#
# 用法：
#   bash scripts/smoke_test.sh
#   DATA_ROOT=/root/autodl-tmp bash scripts/smoke_test.sh
#
# 检查项：
#   1. Python 依赖与 CUDA
#   2. 数据目录、文件数量、单个 .mat 的形状
#   3. 扁平特征 npy 的形状
#   4. 5 个基线仓库是否齐全
#   5. 能否成功读取一个 trial（不依赖 mne 之外的库）
# ============================================================
set -u

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
PASS=0
FAIL=0

ok()   { echo "  [通过] $1"; PASS=$((PASS+1)); }
bad()  { echo "  [失败] $1"; FAIL=$((FAIL+1)); }
warn() { echo "  [提示] $1"; }

echo "============================================================"
echo " 冒烟测试  |  项目: $ROOT"
echo " 数据根目录: $DATA_ROOT"
echo "============================================================"

# ---------- 1. 环境 ----------
echo ""
echo "[1/5] Python 环境"
python - <<'EOF'
import sys, importlib
mods = ["torch","numpy","scipy","sklearn","mne","einops","h5py","pandas"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception:
        missing.append(m)
if missing:
    print("  缺失:", ", ".join(missing)); sys.exit(1)
import torch
print(f"  torch {torch.__version__} | CUDA {torch.cuda.is_available()}")
sys.exit(0)
EOF
[ $? -eq 0 ] && ok "Python 依赖齐全" || bad "Python 依赖缺失（先跑 scripts/setup_autodl.sh）"

# ---------- 2. SEED 原始数据 ----------
echo ""
echo "[2/5] SEED 原始数据"
EEG_DIR="$DATA_ROOT/SEED/Preprocessed_EEG"
if [ -d "$EEG_DIR" ]; then
    N=$(ls "$EEG_DIR"/*.mat 2>/dev/null | wc -l)
    if [ "$N" -ge 45 ]; then ok "Preprocessed_EEG 有 $N 个 .mat（应为 45+4=49）"
    else bad "Preprocessed_EEG 只有 $N 个 .mat，数据不完整"; fi
    [ -f "$EEG_DIR/label.mat" ] && ok "label.mat 存在" || bad "label.mat 缺失"
else
    # 只传了扁平特征、还没传原始数据时，属预期情况，不算失败
    if [ -d "$DATA_ROOT/SEED/Features" ]; then
        warn "暂无 $EEG_DIR（只传了 Features，属预期；跑 LibEER/EmT/FreqDGT 前需补传）"
    else
        bad "找不到 $EEG_DIR"
    fi
fi

# ---------- 3. 扁平特征 ----------
echo ""
echo "[3/5] SEED 扁平特征"
FEAT_DIR="$DATA_ROOT/SEED/Features"
if [ -d "$FEAT_DIR" ]; then
    python - "$FEAT_DIR" <<'EOF'
import sys, os, numpy as np
d = sys.argv[1]
need = ["X_de.npy","X_psd.npy","y.npy","subjects.npy"]
ok = True
for n in need:
    p = os.path.join(d, n)
    if not os.path.exists(p):
        print(f"  缺失 {n}"); ok = False; continue
    a = np.load(p, mmap_mode="r")
    print(f"  {n:<14} {str(a.shape):<18} {a.dtype}")
    if n == "X_de.npy" and a.ndim != 2:
        ok = False
sys.exit(0 if ok else 1)
EOF
    # Features 是可选的加速数据集：主流程用 Preprocessed_EEG，缺了不影响跑实验
    [ $? -eq 0 ] && ok "扁平特征完整" || warn "扁平特征缺失或未传完整（可选，不影响主流程）"
else
    warn "没有 $FEAT_DIR（可选数据集，不影响主流程）"
fi

# ---------- 4. 基线仓库 ----------
echo ""
echo "[4/5] 基线仓库"
for repo in LibEER EmT FreqDGT EEG-Conformer ST-DADGAT; do
    if [ -d "$ROOT/code/baselines/$repo" ]; then
        C=$(find "$ROOT/code/baselines/$repo" -type f | wc -l)
        ok "$repo（$C 个文件）"
    else
        bad "$repo 缺失（跑 bash scripts/clone_baselines.sh）"
    fi
done

# ---------- 5. 读取一个 trial ----------
echo ""
echo "[5/5] 读取单个 trial（验证数据真的能解析）"
if [ -d "$EEG_DIR" ]; then
    python - "$EEG_DIR" <<'EOF'
import sys, os, glob
import numpy as np
import scipy.io as sio
d = sys.argv[1]
fs = sorted(glob.glob(os.path.join(d, "*.mat")))
fs = [f for f in fs if "label" not in os.path.basename(f)]
if not fs:
    print("  没有可读的 .mat"); sys.exit(1)
f = fs[0]
m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
keys = [k for k in m if not k.startswith("__")]
arr = np.array(m[keys[0]])
print(f"  {os.path.basename(f)}: {len(keys)} trial, 首 trial {arr.shape}")
assert arr.shape[0] == 62, f"通道数应为 62，实际 {arr.shape[0]}"
lab = sio.loadmat(os.path.join(d, "label.mat"))["label"].ravel()
print(f"  label: {lab} (取值应为 -1/0/1)")
sys.exit(0)
EOF
    [ $? -eq 0 ] && ok "trial 解析正常（62 通道）" || bad "trial 解析失败"
else
    if [ -d "$DATA_ROOT/SEED/Features" ]; then
        warn "无原始 .mat 可读（只传了 Features，属预期）"
    else
        bad "无数据可读"
    fi
fi

# ---------- 汇总 ----------
echo ""
echo "============================================================"
echo " 结果：通过 $PASS 项，失败 $FAIL 项"
if [ "$FAIL" -eq 0 ]; then
    echo " ✅ 全通，可以开始跑实验"
    echo " 下一步：bash code/experiments/run_libeer_dgcnn.sh"
else
    echo " ❌ 有 $FAIL 项失败，先看 docs/autodl_manual.md 的『常见报错』"
fi
echo "============================================================"
exit $([ "$FAIL" -eq 0 ] && echo 0 || echo 1)

