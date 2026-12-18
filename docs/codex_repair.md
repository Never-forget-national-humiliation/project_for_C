# codex_repair 修复说明

本分支从 `main` 的 `99bd4fa` 开始，集中修复会影响数据完整性、可变长度 trial、图计算和可复现训练的工程问题。

## 已修复

- 数据缓存不再截断到最短 trial。`build_cache` 会右侧零填充到 `T_max`，同时保存 `lengths`、`session` 和 `cache_version`。
- `SEEDTrials` 提供 `window_mask`、`mask_at` 和 `masked_time_mean`，旧缓存缺少 `lengths` 时会发出警告。
- 图模块的 Pearson FC、动态图采样、图时序正则和稀疏正则都支持有效时间窗 mask。
- Transformer、skip 分支和展平通道分支使用 masked mean，补零窗口不会参与表示聚合。
- R0 在 `use_graph=False` 时不再创建 `TriFactorGraph`，参数量统计不包含未使用的图模块。
- 测试集邻接矩阵统计覆盖全部有效测试图窗口，不再只取每折第一个 batch。
- 线性 Logistic Regression 使用有效窗口平均特征。Linear SVM 提高迭代上限并使用适合当前样本规模的 `dual=False`。
- `train_loso_seg.py` 保留用于历史复现，并在运行时提示主实验入口为 `train_loso.py`。

## 主要入口

在 AutoDL 的 `eeg_main` 环境中执行：

```bash
cd /root/autodl-tmp/project_for_C
git fetch origin codex_repair
git switch codex_repair

# 第一次运行或旧缓存只有 seed_de_1s.npz 时重建完整窗口缓存
PYTHONPATH=code python -m src.training.train_loso \
  --data-root /root/autodl-tmp \
  --force-cache \
  --sessions 1 \
  --out results/SEED_LOSO/BADGFormer-codex_repair_seed2024 \
  --epochs 1 --debug
```

正式训练沿用同一入口，去掉 `--debug`，并使用预先登记的 epoch、seed 和验证被试设置。缓存默认路径为：

```text
/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz
```

模型前向的最小验证可以单独运行。它会检查 padding mask、图正则输入和 no-graph
分支，不会生成论文结果。

```bash
cd /root/autodl-tmp/project_for_C
PYTHONPATH=code python scripts/smoke_test_repair.py --device cuda
```

## 当前验证状态

- 已通过 Python 语法编译检查。
- 已用不同长度的合成 `.mat` trial 验证完整窗口缓存、有效长度、masked mean 和 segment 构造。
- 当前 Windows 本地 conda 环境没有 PyTorch，因此 BADG-Former 的前向和反向 smoke test 需要在 AutoDL 的 `eeg_main` 环境执行。
- 本分支没有声称产生新的论文准确率。正式结果必须在修复后的缓存和完整配置下重新生成。
