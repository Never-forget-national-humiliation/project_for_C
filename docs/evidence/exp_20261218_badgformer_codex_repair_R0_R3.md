# 实验记录 · BADG-Former · SEED LOSO · codex_repair 修复缓存下的 R0–R3 重训

- **日期**：2026-12-18 23:23 → 2026-12-19 00:25（北京时间）
- **目的**：在 codex_repair 修复后的 padded 缓存（完整窗口 + mask）下重训 R0–R3 单因素消融（旧 185 窗截断版结果作废）
- **数据集**：SEED，session 1（225 trials）
- **协议**：严格 source-only LOSO（15 折），每折从源被试轮换留 1 个（15 trials）做内部验证选 epoch，目标被试不参与训练/选模型
- **配置**：60 epoch、batch 16、seed 2024、`--val-subjects 1`、`--band-fusion mean`、`--crop-ratio 1.0`、`--repeat 1`；R2/R3 `--graph-topk 10`；R3 `--lambda-temporal 1e-3`
- **代码版本**：分支 `codex_repair`（模型代码 @ `363ba51`；记录与队列脚本 @ `3d22459` 之后的提交）
- **硬件**：RTX 4090（AutoDL）

## 完整命令

```bash
cd /root/code/project_for_C
nohup bash code/experiments/queue_badgformer_codex_repair_R0_R3.sh \
    > logs/badgformer/queue_codex_repair_R0_R3.log 2>&1 &
# 队列内部对每档调用：
#   OUT=results/SEED_LOSO/BADGFormer-${name}-codex_repair_seed2024 \
#   EPOCHS=60 BATCH=16 SEED=2024 \
#   bash code/experiments/run_badgformer_seed.sh --val-subjects 1 <stage flags>
```

## 定义（与旧登记一致）

| 档位 | 相对上一档的唯一变化 |
|---|---|
| R0 | 无图（`--no-graph`）+ 频段等权融合 |
| R1 | 加逐频段动态图（不稀疏、无时序约束） |
| R2 | 加硬 top-10 稀疏（`--graph-topk 10`） |
| R3 | 加图时序约束（`--lambda-temporal 1e-3`） |

## 结果（15 折，seed 2024，padded 缓存 T_max=265）

| 配置 | acc | macro-F1 | 训练耗时 | 参数 |
|---|---|---|---|---|
| R0 | 0.5022 ± 0.1509 | 0.4042 ± 0.1895 | 12.99 min | 389,072（图模块不实例化） |
| R1 | 0.5155 ± 0.1391 | 0.4152 ± 0.1748 | 15.92 min | 394,340 |
| R2 | 0.5333 ± 0.1380 | 0.4406 ± 0.1816 | 16.17 min | 394,340 |
| R3 | 0.5333 ± 0.1380 | 0.4406 ± 0.1816 | 16.58 min | 394,340 |

### 逐被试配对差（15 个被试）

| 对比 | acc 均值差 | 胜/负/平 | macro-F1 均值差 | 胜/负/平 |
|---|---|---|---|---|
| R1 − R0 | +0.0133 | 5/6/4 | +0.0110 | 7/7/1 |
| R2 − R1 | +0.0178 | 5/4/6 | +0.0254 | 5/5/5 |
| R3 − R2 | 0.0000 | 0/0/15 | 0.0000 | 0/0/15 |
| R2 − R0 | +0.0311 | 6/5/4 | +0.0364 | 6/5/4 |

**仍然只能用"未观察到可靠差异"**：胜/负人数接近、单 seed 未做显著性检验，
不能下方法有效性结论。

### 逐被试 acc（供复核）

- R0: `[0.4667, 0.4, 0.4, 0.6, 0.4, 0.7333, 0.4, 0.6667, 0.4, 0.3333, 0.5333, 0.7333, 0.3333, 0.7333, 0.4]`
- R1: `[0.6, 0.4667, 0.7333, 0.6, 0.3333, 0.5333, 0.3333, 0.6667, 0.4, 0.6667, 0.6, 0.6, 0.3333, 0.5333, 0.3333]`
- R2: `[0.6667, 0.4, 0.6, 0.8, 0.3333, 0.5333, 0.5333, 0.6667, 0.4667, 0.6, 0.5333, 0.6, 0.3333, 0.6, 0.3333]`
- R3: 与 R2 完全相同

### 图稀疏度（从 `adjacency.npy` 计算，跨折平均图，仅作方向性检查）

| 配置 | 归一化行熵 | top-10 质量 |
|---|---|---|
| R0 | —（无图，adjacency 全 0） | — |
| R1 | 0.9363 | 0.378 |
| R2 | 0.8353 | 0.552 |
| R3 | 0.8353 | 0.552 |

## 关键发现：R3 的 λ=1e-3 仍然是空测

- R3 与 R2 的 `predictions.npy` **md5 完全相同**（`9983edfb…`），
  `adjacency.npy` md5 不同（`fc36e4ef…` vs `8be5dc6a…`）；
- 与旧 185 窗截断版的结论一致：`graph_temporal_smoothness` 量级 ~2.7e-3，
  × λ=1e-3 ≈ 2.7e-6，相对 CE（0.3–1.0）太小，**这一档配置仍等于没测**。
- `problems.md` P2（量纲/λ 物理意义）在 codex_repair 中没有修复（只加了 mask 支持）。
- 修复版缓存下的 λ∈{1,10,100} 强度扫描已排入夜间队列。

## 观察

- 与旧 185 窗截断版相比数值全部上升（R0 0.4844→0.5022；R1 0.4533→0.5155；
  R2 0.5022→0.5333），但缓存变了，**不能把差异归因于修复或模型**；单 seed。
- R0 参数 389,072（无图分支不再实例化图模块，P8 修复后口径正确）；
  R1–R3 参数 394,340。
- 平均 train acc：R0 0.695 / R1 0.675 / R2 0.702 / R3 0.702；best epoch 范围 1–55。

## 产物

| 类型 | 路径 |
|---|---|
| 日志 | `logs/badgformer/{R0,R1,R2,R3}-codex_repair_seed2024.log`、`logs/badgformer/queue_codex_repair_R0_R3.log` |
| 结果 | `results/SEED_LOSO/BADGFormer-R{0,1,2,3}-codex_repair_seed2024/`（metrics / predictions / labels / features / band_gates / adjacency） |

## 未验证 / 风险

- 单 seed（2024）；多 seed（2025/2026）、R4、λ 扫描、epoch 预算、3-session
  已排入 `queue_badgformer_codex_repair_multiseed.sh` 夜间队列（deadline 2026-12-19 13:00）。
- 未做 Wilcoxon + Holm 校正。
- 内层验证只有 15 trials/折，best epoch 1–55 波动大（P4 未解决）。
- 无特征归一化（P9 未解决）。
