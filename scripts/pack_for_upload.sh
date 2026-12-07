#!/usr/bin/env bash
# ============================================================
# 打包项目为 zip，用于上传 AutoDL
#
# 用法：bash scripts/pack_for_upload.sh
# 产物：dist/project_for_C_<日期>.zip（约 3-5 MB，只含代码与文档）
#
# 排除：data/ results/ logs/ 各类缓存 .git 以及大文件
# 说明：用 Python zipfile 实现，跨 Windows/Linux 一致
# ============================================================
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p dist

python - <<'EOF'
import os, sys, zipfile, datetime

# Windows 控制台默认 GBK，强制 UTF-8 输出，避免 emoji/中文报错
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

root = os.getcwd()
stamp = datetime.date.today().strftime("%Y%m%d")
out = os.path.join(root, "dist", f"project_for_C_{stamp}.zip")

# 目录级排除（按路径前缀匹配）
EXCLUDE_DIRS = {
    "data", "results", "logs", "dist", ".git", ".idea", ".vscode",
    "__pycache__", ".ipynb_checkpoints", "checkpoints",
}
# 扩展名排除（大文件 / 产物 / 数据）
EXCLUDE_EXT = {
    ".pth", ".pt", ".ckpt", ".npy", ".npz", ".pkl", ".mat",
    ".pyc", ".pyo", ".so", ".zip", ".tar", ".gz", ".7z",
    ".pdf", ".png", ".jpg", ".jpeg",
}
# 白名单：这些文件即使扩展名/目录被排除也要保留
KEEP = {
    "data/README.md", "results/README.md", "logs/README.md",
}

count = 0
total = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""

        # 剪枝
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]

        for fn in filenames:
            rel = f"{rel_dir}/{fn}" if rel_dir else fn
            rel_norm = rel.replace("\\", "/")
            if rel_norm in KEEP:
                pass
            else:
                ext = os.path.splitext(fn)[1].lower()
                if ext in EXCLUDE_EXT:
                    continue
                if any(part in EXCLUDE_DIRS for part in rel_norm.split("/")[:-1]):
                    continue

            full = os.path.join(dirpath, fn)
            size = os.path.getsize(full)
            # 单文件 >20 MB 跳过（防止误打包大文件）
            if size > 20 * 1024 * 1024 and rel_norm not in KEEP:
                print(f"  [跳过] 大文件 {rel_norm} ({size/1e6:.1f} MB)")
                continue
            z.write(full, rel_norm)
            count += 1
            total += size

    # 目录被剪枝后，白名单里的 README 需单独补回
    for rel in sorted(KEEP):
        full = os.path.join(root, rel)
        if os.path.exists(full) and rel.replace("\\", "/") not in z.namelist():
            z.write(full, rel.replace("\\", "/"))
            count += 1
            total += os.path.getsize(full)

print(f"\n✅ 打包完成: {out}")
print(f"   文件数: {count}")
print(f"   原始大小: {total/1e6:.2f} MB")
print(f"   zip 大小: {os.path.getsize(out)/1e6:.2f} MB")
EOF

echo ""
echo "下一步：把 dist/ 下的 zip 上传到 AutoDL 的 /root/autodl-tmp/ 后："
echo "  cd /root/autodl-tmp && mkdir -p project_for_C && unzip project_for_C_*.zip -d project_for_C && cd project_for_C"
echo "  bash scripts/setup_autodl.sh"
echo "  bash scripts/smoke_test.sh"
echo ""
echo "⚠️  数据不在 zip 里，需按 data/README.md 单独上传。"

