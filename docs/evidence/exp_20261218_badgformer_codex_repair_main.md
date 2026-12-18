# 实验记录 · BADG-Former · SEED LOSO · codex_repair 修复缓存后的正式训练

- **日期**：2026-12-18 23:07 → 23:23（北京时间）
- **目的**：在 codex_repair 修复后的 padded 缓存（完整窗口 + mask）下，按 `docs/codex_repair.md` 的正式入口重训 BADG-Former 主配置
- **数据集**：SEED，session 1
- **协议**：严格 source-only LOSO（15 折），每折从源被试轮换留 1 个做内部验证选 epoch，目标被试不参与训练/选模型
- **模型**：BADG-Former（`train_loso.py` 默认主配置：三源邻接 + 稠密逐频段动态图 + 2 层 GCN + 频段共享 Transformer + 频段门控融合 + CE）
- **配置**：60 epoch、batch 16、lr 1e-3、weight_decay 1e-4、d_model 64、dropout 0.2、seed 2024、`--val-subjects 1`、`--band-fusion gate`、`--graph-topk 0`（稠密图）、无辅助损失、`--sessions 1`
- **代码版本**：分支 `codex_repair` @ `363ba51`（`repair: harden input and smoothing validation`），未改动模型代码
- **硬件**：RTX 4090（AutoDL）
- **耗时**：15.78 分钟

## 完整命令

```bash
cd /root/code/project_for_C
# ① 修复版模型 smoke test（已验证通过：MODEL_REPAIR_SMOKE_OK device=cuda）
PYTHONPATH=code python scripts/smoke_test_repair.py --device cuda

# ② 重建完整窗口缓存（已验证：old 185 窗截断 → padded T_max=265）
PYTHONPATH=code python -u -m src.training.train_loso \
  --data-root /root/autodl-tmp --force-cache --sessions 1 \
  --out results/SEED_LOSO/BADGFormer-codex_repair_seed2024 --epochs 1 --debug

# ③ 正式训练（调试产物已清除后运行）
PYTHONPATH=code python -u -m src.training.train_loso \
  --data-root /root/autodl-tmp --sessions 1 \
  --out results/SEED_LOSO/BADGFormer-codex_repair_seed2024 \
  --epochs 60 --batch-size 16 --seed 2024 --val-subjects 1 \
  > logs/badgformer/BADGFormer-codex_repair_seed2024.log 2>&1 &
```

## 数据与缓存

- 新缓存：`/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz`
  - `X=(675, 265, 62, 5)` float32，`lengths` 范围 185..265（旧缓存 `seed_de_1s.npz` 截断为 185，保留 81.8% 窗口）
  - 字段：`X, lengths, y, subject, files, session, cache_version=2`
- session 1 子集：225 trials（15 被试 × 15 trial），每折训练 195 / 内部验证 15 / 测试 15 trials
- 缓存由 `--force-cache` 从 `Preprocessed_EEG/*.mat` 重建（49 个文件：45 被试文件 + label/namefile_list/readme/short_name）

## 结果（15 折，seed 2024）

| 指标 | 值 | 备注 |
|---|---|---|
| 窗口 acc | 0.5022 ± 0.1231 | 15 折均值 ± 标准差（ddof=1） |
| 窗口 macro-F1 | 0.4015 ± 0.1511 | 主指标 |
| 每类 F1 | [0.4183, 0.5106, 0.5769] | 类 0/1/2 |
| 混淆矩阵 | [[32,19,24],[27,36,12],[19,11,45]] | n=225 |
| 参数量 | 394,340（0.39M） | 含全部模块（有图） |
| 训练耗时 | 15.78 min | 15 折合计 |

逐被试 acc：
`[0.6667, 0.4667, 0.6000, 0.6667, 0.4667, 0.4000, 0.3333, 0.6667, 0.4000, 0.5333, 0.3333, 0.5333, 0.3333, 0.5333, 0.6000]`

逐被试 macro-F1：
`[0.5556, 0.3718, 0.5848, 0.6548, 0.3556, 0.2824, 0.2402, 0.5411, 0.2963, 0.4461, 0.1667, 0.4222, 0.1667, 0.4329, 0.5046]`

内部验证最优 epoch 范围：1–54。

## 观察

- 训练 loss 正常下降（折 1 约 2.1 → 0.4 量级），无发散。
- 内层验证（1 个源被试 = 15 trials）选出的最优 epoch 跨度仍很大（1–54），与旧版观察一致，选模型噪声大。
- 与前版结果（185 窗截断缓存）**不可直接比较**：本次是修复后缓存 + 默认主配置（gate 融合 + 稠密图），
  并非 2026-12-09 R0–R3 消融中的任何一档（R0–R3 全部用 `--band-fusion mean`）。
  R0–R3 已在修复后的缓存下另行重训（见 `exp_20261218_badgformer_codex_repair_R0_R3.md`）。

## 产物

| 类型 | 路径 |
|---|---|
| 日志 | `logs/badgformer/BADGFormer-codex_repair_seed2024.log` |
| 结果 | `results/SEED_LOSO/BADGFormer-codex_repair_seed2024/`（`metrics.json`、`predictions.npy`、`labels.npy`、`features.npy`、`band_gates.npy`、`adjacency.npy`） |
| 缓存 | `/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz`（本地数据盘，不入库） |

## 结论

- [x] 完成：codex_repair 修复版代码 + 完整窗口缓存的首次正式训练跑通（15 折全部完成，产物齐备）。
- [ ] 未得出方法有效性结论：单 seed、无被试级配对检验，且本次配置不是 vs R0–R3 的单因素对照。

## 未验证 / 风险

- 单 seed（2024）；无多种子、无被试级配对检验（Wilcoxon + Holm）。
- 仍无特征归一化（problems.md P9）；内层验证仅 15 trials（P4）；时间预算 60 epoch 无依据（P12）。
- 修复后数字与旧报告数字不可比（缓存变了），`docs/results_summary.md` 的旧表仍需更新。
- 本次 run 是 `train_loso.py` 默认主配置（gate 融合 + 稠密图）；与 R0–R3 消融的边界需在论文里讲清。
