# LibEER protocol_v2 patch

> 此补丁仅供历史追溯。新实验直接导入上游模型，由 [v3 统一训练器](../../src/training/train_loso.py) 负责划分、选模和归档。请勿给新实验应用本补丁。

本目录保存 LibEER 的**协议补丁**，不提交第三方基线源码本身。

## 补丁内容

`libeer_protocolv2.patch` 对以下文件做最小修改：

- `DGCNN_train.py`
- `RGNN_train.py`
- `Trainer/training.py`
- `Trainer/graphTraining.py`
- `config/setting.py`
- `data_utils/split.py`

具体包括：

1. 新增 `seed_sub_independent_leave_one_out_val_setting`
   - 每折：13 个源被试训练
   - 1 个源被试做内部验证
   - 1 个目标被试只做最终测试
   - 目标被试不参与训练、验证、checkpoint 选择
2. 新增 `leave-one-out-val` split
3. 每个 fold 单独保存：
   - `checkpoint-bestmacro-f1`
   - `test_predictions.npz`（logits / labels / trial_ids / test_sub_label）
4. 修复 `test_sub_label` 参数不兼容
5. 增加 window-level 与 trial-level 评估所需的 logits 保存

## 使用方式

```bash
# 1. 复制原始 LibEER 到工作目录
cp -a code/baselines/LibEER/LibEER /root/autodl-tmp/work/LibEER_run

# 2. 应用补丁
cd /root/autodl-tmp/work/LibEER_run
patch -p1 < /root/code/project_for_C/code/experiments/patches/libeer_protocolv2.patch

# 3. 运行（默认 PATCHED_DIR 就是 /root/autodl-tmp/work/LibEER_run）
cd /root/code/project_for_C
bash code/experiments/run_libeer_dgcnn_protocolv2.sh
bash code/experiments/run_libeer_rgnn_protocolv2.sh
```

如果工作目录不同，设置：

```bash
PATCHED_DIR=/your/path/LibEER_run bash code/experiments/run_libeer_dgcnn_protocolv2.sh
```

## 注意

- `code/baselines/` 是第三方源码目录，本项目规则是只读，不直接修改。
- 本 patch 只用于复现实验，不改变 LibEER 的模型定义和训练超参。
