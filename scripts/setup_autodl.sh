#!/usr/bin/env bash
# ============================================================
# AutoDL 环境一键配置
#
# 推荐镜像（二选一，都能跑）：
#   ① PyTorch 2.1.2 + Python 3.10 + CUDA 11.8   ← 首选（PyG 轮子最全）
#   ② PyTorch 2.1.0 + Python 3.10 + CUDA 12.1
# 硬性要求：torch >= 2.0（4090 是 sm_89）、Python = 3.10（不要 3.12）
# 用法：
#   bash scripts/setup_autodl.sh              # 配主环境（用镜像自带 python）
#   bash scripts/setup_autodl.sh --with-libeer # 同时建 LibEER 专用环境（较慢，约 10 分钟）
#   bash scripts/setup_autodl.sh --check       # 只做环境自检，不安装
#
# 设计说明：
#   * 主环境直接用镜像自带 python（已带 torch 2.1 + CUDA），避免重复下载 2.5 GB torch
#   * LibEER 需要 Python 3.9 + torch 1.13，单独建 conda 环境隔离
#   * 不修改任何仓库源码；不下载数据
# ============================================================
set -u

# AutoDL 非交互 SSH 下 conda 可能未初始化，手动补 PATH
if ! command -v python >/dev/null 2>&1 && [ -x /root/miniconda3/bin/python ]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

WITH_LIBEER=0
CHECK_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --with-libeer) WITH_LIBEER=1 ;;
        --check)       CHECK_ONLY=1 ;;
    esac
done

# ------------------------------------------------------------
# 0. 环境自检函数
# ------------------------------------------------------------
check_env() {
    echo ""
    echo "===== 环境自检 ====="
    python - <<'EOF'
import importlib, sys
print(f"Python {sys.version.split()[0]}")
mods = ["torch","numpy","scipy","sklearn","pandas","h5py","tqdm","yaml",
        "matplotlib","openpyxl","chardet","einops","mne","torch_geometric"]
ok = True
for mod in mods:
    try:
        m = importlib.import_module(mod)
        print(f"  [OK]   {mod:<16} {getattr(m,'__version__','?')}")
    except Exception as e:
        print(f"  [缺失] {mod:<16} {type(e).__name__}")
        ok = False
try:
    import torch
    print(f"  CUDA 可用: {torch.cuda.is_available()}", end="")
    if torch.cuda.is_available():
        print(f" | GPU: {torch.cuda.get_device_name(0)} | 显存 {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    else:
        print("（无卡模式下正常；开卡后应为 True）")
except Exception:
    ok = False
try:
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ["Noto Sans CJK SC","WenQuanYi Micro Hei","SimHei"] if n in fonts]
    print(f"  中文字体: {cjk if cjk else '[警告] 未找到，图中中文会显示为方块'}")
except Exception:
    pass
sys.exit(0 if ok else 1)
EOF
}

if [ "$CHECK_ONLY" = "1" ]; then
    check_env
    exit $?
fi

# ------------------------------------------------------------
# 1. pip 国内源
# ------------------------------------------------------------
echo "===== 1/5 配置 pip 清华源 ====="
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple >/dev/null 2>&1 || true
echo "  ✓ 已配置"

# ------------------------------------------------------------
# 2. 主环境依赖
# ------------------------------------------------------------
echo "===== 2/5 安装主环境依赖（eeg_main）====="
python -c "import sys; assert sys.version_info[:2]==(3,10), f'当前 Python {sys.version.split()[0]}，推荐用 3.10 镜像'" \
    || echo "  [警告] 镜像 Python 版本不是 3.10，部分老仓库可能不兼容"

pip install -r requirements-main.txt

# torch-geometric 的可选加速算子（失败不影响主流程；PyG>=2.3 不强制依赖）
python - <<'EOF' || echo "  [提示] torch-scatter/torch-sparse 未安装（非必需，PyG 会用原生 scatter 代替，仅稍慢）"
import torch, subprocess, sys
if not torch.cuda.is_available():
    sys.exit(1)

# 按实际 torch 与 CUDA 版本拼 PyG 轮子索引；镜像可能是 cu118 或 cu121
torch_ver = torch.__version__.split("+")[0]          # 如 2.1.2
cuda_ver = (torch.version.cuda or "12.1").replace(".", "")  # 11.8 -> 118, 12.1 -> 121
short = ".".join(torch_ver.split(".")[:2]) + ".0"    # 2.1.2 -> 2.1.0（PyG 索引按 x.y.0 命名）

candidates = [
    f"https://data.pyg.org/whl/torch-{short}+cu{cuda_ver}.html",
    f"https://data.pyg.org/whl/torch-{torch_ver}+cu{cuda_ver}.html",
]
for url in candidates:
    r = subprocess.run([sys.executable, "-m", "pip", "install",
                        "torch-scatter", "torch-sparse", "-f", url],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode == 0:
        print(f"  ✓ torch-scatter/torch-sparse 已安装（{url}）")
        sys.exit(0)
sys.exit(1)
EOF

# ------------------------------------------------------------
# 3. 中文字体（脑地形图/混淆矩阵中文标签）
# ------------------------------------------------------------
echo "===== 3/5 安装中文字体 ====="
if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq fonts-noto-cjk >/dev/null 2>&1 \
        && echo "  ✓ Noto CJK 已安装" \
        || echo "  [警告] 字体安装失败，可手动：apt-get install -y fonts-noto-cjk"
else
    echo "  [跳过] 非 apt 系统"
fi

# 系统装了字体后，matplotlib 的字体缓存仍是旧的，必须重建才能识别
echo "  → 重建 matplotlib 字体缓存"
rm -rf /root/.cache/matplotlib 2>/dev/null || true
python - <<'PY' 2>/dev/null || true
from matplotlib import font_manager
cjk = sorted({f.name for f in font_manager.fontManager.ttflist
              if "CJK" in f.name or f.name in ("SimHei", "WenQuanYi Micro Hei")})
print("  ✓ 可用中文字体:", cjk[:4] if cjk else "[警告] 仍未找到")
PY

# ------------------------------------------------------------
# 4. LibEER 隔离环境
# ------------------------------------------------------------
if [ "$WITH_LIBEER" = "1" ]; then
    echo "===== 4/5 创建 LibEER 专用环境（Python 3.9）====="
    if ! command -v conda >/dev/null 2>&1; then
        echo "  [错误] 找不到 conda，请用 AutoDL miniconda 镜像或手动创建"
    elif conda env list | grep -q "^eeg_libeer "; then
        echo "  [跳过] eeg_libeer 已存在"
    else
        conda create -y -n eeg_libeer python=3.9 >/dev/null 2>&1 && echo "  ✓ 环境已创建"

        # 注意：conda run 里执行的 pip 要指向新环境
        conda run -n eeg_libeer python -m pip config set global.index-url \
            https://pypi.tuna.tsinghua.edu.cn/simple >/dev/null 2>&1 || true

        echo "  → 安装 torch 1.13.0（PyPI 轮子自带 cu117，清华源比 pytorch 源快）"
        # 不要同时装 torchvision/torchaudio 的其他版本：0.14.1/0.13.1 对应 torch 1.13.1，会解析冲突
        conda run -n eeg_libeer python -m pip install \
            torch==1.13.0 torchaudio==0.13.0 \
            -i https://pypi.tuna.tsinghua.edu.cn/simple

        echo "  → 安装其余依赖"
        conda run -n eeg_libeer python -m pip install -r requirements-libeer.txt \
            -i https://pypi.tuna.tsinghua.edu.cn/simple

        echo "  → 安装 braindecode（必须 --no-deps，否则会升级 torch 到 2.x）"
        conda run -n eeg_libeer python -m pip install --no-deps braindecode==0.8.1 \
            -i https://pypi.tuna.tsinghua.edu.cn/simple || \
            echo "  [警告] braindecode 安装失败，FBSTCNet 会不可用（不影响 DGCNN/RGNN/TSception）"

        echo "  ✓ LibEER 环境完成（激活命令：conda activate eeg_libeer）"
    fi
else
    echo "===== 4/5 跳过 LibEER 环境（需要时加 --with-libeer）====="
fi

# ------------------------------------------------------------
# 5. 自检
# ------------------------------------------------------------
echo "===== 5/5 主环境自检 ====="
check_env || echo "  [警告] 有依赖缺失，请检查上面的输出"

echo ""
echo "============================================================"
echo " 配置完成。下一步："
echo "   1) 确认数据在 \$DATA_ROOT/SEED/Preprocessed_EEG/（默认 /root/autodl-tmp）"
echo "   2) bash scripts/smoke_test.sh      # 验证数据与代码连通"
echo "   3) bash code/experiments/run_libeer_dgcnn.sh   # 跑第一个基线"
echo "============================================================"

