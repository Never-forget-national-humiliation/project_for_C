#!/usr/bin/env bash
# ============================================================
# 拉取 5 个基线仓库到 code/baselines/
#
# 说明：
#   1. 本机直连 github.com 会被重置，因此按 "ghproxy 镜像 → codeload 压缩包" 顺序回退
#   2. 克隆后删除各仓库自带的 .git，使整个项目成为单一文件树，方便打包上传 AutoDL
#   3. EEG-Conformer 复用本地已有且已改造的版本（codes/conformer_seed/EEG-Conformer-main），
#      不重新下载，避免丢掉 conformer_seed_1s_5fold.py 等适配脚本
#
# 用法：bash scripts/clone_baselines.sh
# ============================================================
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/code/baselines"
mkdir -p "$DEST"

# 仓库清单：名称|GitHub 路径|分支
REPOS="
LibEER|XJTU-EEG/LibEER|main
EmT|yi-ding-cs/EmT|main
FreqDGT|NZWANG/FreqDGT|main
ST-DADGAT|cvmdsp/ST-DADGAT|main
"

# 依次尝试：直连 → ghproxy → codeload 压缩包
fetch_repo() {
    local name="$1" path="$2" branch="$3"
    local target="$DEST/$name"

    if [ -d "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null)" ]; then
        echo "[跳过] $name 已存在"
        return 0
    fi

    echo "[克隆] $name ..."
    if git clone --depth 1 "https://github.com/$path.git" "$target" 2>/dev/null; then
        echo "  ✓ 直连成功"
    elif git clone --depth 1 "https://ghproxy.net/https://github.com/$path.git" "$target" 2>/dev/null; then
        echo "  ✓ ghproxy 镜像成功"
    else
        echo "  → 改用 codeload 压缩包"
        local tmp="$DEST/.tmp_$name"
        rm -rf "$tmp" && mkdir -p "$tmp"
        if curl -sL --max-time 180 -o "$tmp/repo.tar.gz" \
            "https://codeload.github.com/$path/tar.gz/refs/heads/$branch"; then
            tar -xzf "$tmp/repo.tar.gz" -C "$tmp" || { echo "  ✗ 解压失败"; rm -rf "$tmp"; return 1; }
            mv "$tmp"/*/ "$target" && rm -rf "$tmp"
            echo "  ✓ codeload 成功"
        else
            echo "  ✗ 全部方式失败"
            rm -rf "$tmp"
            return 1
        fi
    fi

    # 删除自带 .git，保持单一文件树
    rm -rf "$target/.git"
    return 0
}

echo "$REPOS" | while IFS='|' read -r name path branch; do
    [ -z "$name" ] && continue
    fetch_repo "$name" "$path" "$branch" || echo "[失败] $name 需要手工处理"
done

# ---- EEG-Conformer：复用本地已有版本 ----
SRC="/e/AAA_scientific_studies/codes/conformer_seed/EEG-Conformer-main"
if [ -d "$SRC" ] && [ ! -d "$DEST/EEG-Conformer" ]; then
    echo "[复制] EEG-Conformer（本地已改造版）"
    mkdir -p "$DEST/EEG-Conformer"
    # 只复制代码与文档，排除缓存和结果
    (cd "$SRC" && tar -cf - \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
        --exclude='results' --exclude='*.bat' .) | (cd "$DEST/EEG-Conformer" && tar -xf -)
    echo "  ✓ 已复制（含用户改造的 conformer_seed_1s_5fold.py）"
else
    echo "[跳过] EEG-Conformer 已存在或源目录不存在"
fi

echo ""
echo "===== 克隆结果 ====="
for d in "$DEST"/*/; do
    [ -d "$d" ] || continue
    printf "  %-16s %s 个文件\n" "$(basename "$d")" "$(find "$d" -type f | wc -l)"
done

