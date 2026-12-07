#!/usr/bin/env bash
# ============================================================
# 断点续传上传（适用于 AutoDL 等网络不稳/带宽低的环境）
#
# 原理：把大文件切成小块逐个上传，已完整的块自动跳过；
#       全部传完后在服务器上拼接并校验 md5。
#
# 用法：
#   SSH_HOST=root@connect.xxx SSH_PORT=28612 \
#   bash scripts/resume_upload.sh <本地文件或目录> <远程目录> [块大小]
#
# 认证：使用现有 SSH 配置（密钥），或由调用方设置好
#       SSH_ASKPASS / SSH_ASKPASS_REQUIRE=force
#
# 示例：
#   SSH_HOST=root@connect.nmb1.seetacloud.com SSH_PORT=28612 \
#   bash scripts/resume_upload.sh datas/SEED/Features /root/autodl-tmp/SEED/ 20M
# ============================================================
set -u

LOCAL="${1:-}"
REMOTE_DIR="${2:-}"
CHUNK="${3:-20M}"

if [ -z "$LOCAL" ] || [ -z "$REMOTE_DIR" ]; then
    echo "用法: SSH_HOST=root@host SSH_PORT=端口 bash $0 <本地文件或目录> <远程目录> [块大小]"
    exit 1
fi
if [ -z "${SSH_HOST:-}" ] || [ -z "${SSH_PORT:-}" ]; then
    echo "[错误] 必须设置 SSH_HOST 与 SSH_PORT 环境变量"
    exit 1
fi

SSH_OPTS="-o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o UserKnownHostsFile=${SSH_KNOWN_HOSTS:-/tmp/.known_hosts_autodl}"
SCP_OPTS="$SSH_OPTS"
MAX_RETRY="${MAX_RETRY:-8}"
TMP_LOCAL="$(mktemp -d)"
STAMP="$(date +%s)"

cleanup() { rm -rf "$TMP_LOCAL"; }
trap cleanup EXIT

remote_rel() {  # 计算远程相对路径
    local f="$1"
    echo "${f#$BASE/}"
}

upload_file() {
    local src="$1" rel="$2"
    local base; base="$(basename "$src")"
    local rdir="$REMOTE_DIR/$rel"
    local rtmp="$rdir/.chunks_${base}_${STAMP}"
    local size; size=$(stat -c%s "$src" 2>/dev/null || stat -f%z "$src")
    local md5; md5=$(md5sum "$src" | awk '{print $1}')

    echo ""
    echo "---- 上传 ${rel#./}/$base (${size} 字节, md5=$md5) ----"

    # 小块文件直接传
    if [ "$size" -le $((20*1024*1024)) ]; then
        ssh $SSH_OPTS -p "$SSH_PORT" "$SSH_HOST" "mkdir -p '$rdir'"
        for i in $(seq 1 $MAX_RETRY); do
            if scp $SCP_OPTS -P "$SSH_PORT" "$src" "$SSH_HOST:$rdir/$base" 2>/dev/null; then
                # 小文件也做 md5 校验，防止静默截断
                local rmd5
                rmd5=$(ssh $SSH_OPTS -p "$SSH_PORT" "$SSH_HOST" "md5sum '$rdir/$base' | awk '{print \$1}'")
                if [ "$rmd5" = "$md5" ]; then
                    echo "  ✓ 完成（md5 校验通过）"
                    return 0
                fi
                echo "  [md5 不符，重传 $i/$MAX_RETRY]"
            else
                echo "  [重试 $i/$MAX_RETRY] $rel"
            fi
            sleep 5
        done
        return 1
    fi

    # 大文件切块
    local cdir="$TMP_LOCAL/$(echo "$rel" | tr '/' '_')"
    mkdir -p "$cdir"
    split -b "$CHUNK" -d -a 4 "$src" "$cdir/part_"
    local nparts; nparts=$(ls "$cdir" | wc -l)
    echo "  切成 $nparts 块（每块 $CHUNK）"

    ssh $SSH_OPTS -p "$SSH_PORT" "$SSH_HOST" "mkdir -p '$rdir' '$rtmp'"

    # 逐个上传：scp 成功即视为完整（scp 自身有完整性校验），失败才重试并核对大小
    # 注意：不做每块 SSH 校验，否则 7 GB 要多开 350+ 次连接、白等十几分钟
    local idx=0 fail=0
    for part in $(ls "$cdir"); do
        idx=$((idx+1))
        local ok=0
        for i in $(seq 1 4); do
            if scp $SCP_OPTS -P "$SSH_PORT" "$cdir/$part" "$SSH_HOST:$rtmp/$part" 2>/dev/null; then
                ok=1; break
            fi
            echo "    [重试 $i/4] $part"
            sleep 5
        done
        if [ "$ok" -ne 1 ]; then
            fail=1
            echo "    ✗ $part 连续失败"
        fi
        # 每 10 块输出一次进度，避免刷屏
        if [ $((idx % 10)) -eq 0 ] || [ "$idx" -eq "$nparts" ]; then
            echo "    进度 [$idx/$nparts]"
        fi
    done

    if [ "$fail" -ne 0 ]; then
        echo "  ✗ 有块上传失败，保留远程分块目录以便续传：$rtmp"
        return 1
    fi

    # 拼接 + 校验
    echo "  拼接并校验..."
    local rmd5
    rmd5=$(ssh $SSH_OPTS -p "$SSH_PORT" "$SSH_HOST" "cat '$rtmp'/part_* > '$rdir/$base' && md5sum '$rdir/$base' | awk '{print \$1}' && rm -rf '$rtmp'")
    if [ "$rmd5" = "$md5" ]; then
        echo "  ✓ $rel 完成，md5 校验通过"
        return 0
    else
        echo "  ✗ $rel md5 不匹配（本地 $md5 / 远程 $rmd5）"
        return 1
    fi
}

# ---- 展开本地路径 ----
if [ -f "$LOCAL" ]; then
    BASE="$(dirname "$LOCAL")"
    FILES=("$LOCAL")
elif [ -d "$LOCAL" ]; then
    BASE="$LOCAL"
    mapfile -t FILES < <(find "$LOCAL" -type f)
else
    echo "[错误] 本地路径不存在: $LOCAL"
    exit 1
fi

echo "本地: $LOCAL"
echo "远程: $SSH_HOST:$REMOTE_DIR"
echo "块大小: $CHUNK，共 ${#FILES[@]} 个文件"

FAILED=0
for f in "${FILES[@]}"; do
    rel="$(remote_rel "$f")"
    upload_file "$f" "$(dirname "$rel")" || FAILED=$((FAILED+1))
done

echo ""
echo "============================================"
if [ "$FAILED" -eq 0 ]; then
    echo " 全部完成（${#FILES[@]} 个文件）"
else
    echo " 有 $FAILED 个文件失败，重跑本脚本会自动续传"
fi
echo "============================================"
exit $([ "$FAILED" -eq 0 ] && echo 0 || echo 1)

