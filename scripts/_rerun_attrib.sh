#!/usr/bin/env bash
# 等待特征导出完成，然后重跑归因实验（标签已修复）
set -u
cd /root/autodl-tmp/project_for_C || exit 1

while pgrep -f "[e]xport_libeer_features.py" >/dev/null 2>&1; do sleep 30; done
sleep 5

# 校验标签不是全 0
/root/miniconda3/bin/python - <<'PY'
import numpy as np
d = np.load("/root/autodl-tmp/SEED/cache/libeer_de_lds_s1.npz")
c = np.bincount(d["y"])
print("label counts:", c)
assert len(c) > 1 and c.max() < len(c), "标签仍然异常"
PY
if [ $? -ne 0 ]; then echo "标签异常，终止"; exit 1; fi

rm -rf results/SEED_LOSO/DGCNNBand-LibEERFeat_seed2024
OUT=/root/autodl-tmp/project_for_C/results/SEED_LOSO/DGCNNBand-LibEERFeat_seed2024 \
CACHE=/root/autodl-tmp/SEED/cache/libeer_de_lds_s1.npz \
SEG_LEN=1 EPOCHS=15 BATCH=128 SESSIONS=1 \
MODEL=dgcnn_band DROPOUT=0.5 GSTRIDE=1 SMOOTH=0 \
    bash code/experiments/run_badgformer_seg.sh > /tmp/dgcnn_band_libeerfeat.log 2>&1

echo "attrib done"

