# 实验记录 · BADG-Former · SEED LOSO · codex_repair 夜间补课队列（多 seed / R4 / λ 扫描 / epoch 预算 / 3-session）

- **日期**：2026-12-19 00:25 → 13:08（北京时间，约 12.7 小时）
- **目的**：在 2026-12-19 14:00 前充分利用 4090，补齐 `docs/results_summary.md`
  「仍然缺的结果」：R0–R4 多 seed（3→5 seeds）、R4 档、R3 λ 扫描、epoch 预算、3-session 鲁棒性
- **数据集/协议**：SEED，严格 source-only LOSO（15 折），session 1（225 trials，另注明除外）；
  每折从源被试轮换留 1 个（15 trials）内部验证按 val macro-F1 选 epoch；目标被试不参与训练/选模型
- **公共配置**：60 epoch、batch 16、`--val-subjects 1`、`--crop-ratio 1.0`、`--repeat 1`；R0–R3 `--band-fusion mean`；
  R2/R3/R4 `--graph-topk 10`；R3/R4 `--lambda-temporal 1e-3`；R4 `--band-fusion gate`
- **代码版本**：分支 `codex_repair`（模型代码同前，未改模型；新增统计脚本与队列脚本）
- **硬件**：RTX 4090（AutoDL）

## 完整命令

```bash
cd /root/code/project_for_C
nohup bash code/experiments/queue_badgformer_codex_repair_multiseed.sh \
    > logs/badgformer/queue_codex_repair_multiseed.log 2>&1 &

# 统计（被试级配对 Wilcoxon + Holm）：
PYTHONPATH=code python scripts/analyze_codex_repair_results.py \
    --root results/SEED_LOSO \
    --out docs/evidence/codex_repair_multiseed_stats.json
```

队列带 deadline 2026-12-19 13:00：到点后不再启动新任务。实际 13:08 结束，**失败 0 个**，
最后 5 个任务按计划跳过（R3/R4 sess123 seeds 2025/2026、R2 sess123 seed 2026）。

## 结果 1：R0–R4 五 seed（被试级，n=15；多种子先在被试内平均）

| 配置 | seeds | acc | macro-F1 | 备注 |
|---|---|---|---|---|
| R0 无图 + 等权融合 | 2024–2028 | **0.5307 ± 0.1156** | **0.4397 ± 0.1529** | 有效参数 389,072 |
| R1 + 逐频段动态图 | 2024–2028 | 0.5182 ± 0.0984 | 0.4200 ± 0.1201 | 394,340 |
| R2 + 硬 top-10 | 2024–2028 | 0.5067 ± 0.0943 | 0.4053 ± 0.1179 | |
| R3 + 时序约束 λ=1e-3 | 2024–2028 | 0.5040 ± 0.0936 | 0.4017 ± 0.1165 | **≈R2，仍为空测** |
| R4 + 频段门控（R3+gate） | 2024–2028 | 0.5209 ± 0.1040 | 0.4198 ± 0.1348 | |

逐 seed 均值（acc）：

- R0: [0.5022, 0.5556, 0.5511, 0.5244, 0.5200]
- R1: [0.5155, 0.5689, 0.5067, 0.4978, 0.5022]
- R2: [0.5333, 0.5644, 0.4711, 0.5067, 0.4578]
- R3: [0.5333, 0.5511, 0.4711, 0.5067, 0.4578]
- R4: [0.4755, 0.5733, 0.5156, 0.5244, 0.5155]

## 结果 2：预设对比（R0–R4，5 seeds，被试级配对 Wilcoxon + Holm）

| 对比 | acc 均值差 | 胜/负/平 | acc p / Holm | macro-F1 均值差 | 胜/负/平 | F1 p / Holm |
|---|---|---|---|---|---|---|
| R1 − R0 | −0.0124 | 8/5/2 | 0.972 / 1.0 | −0.0198 | 9/6/0 | 0.934 / 1.0 |
| R2 − R1 | −0.0116 | 5/8/2 | 0.294 / 1.0 | −0.0146 | 6/9/0 | 0.252 / 1.0 |
| R3 − R2 | −0.0027 | 0/1/14 | 0.317 / 1.0 | −0.0036 | 0/1/14 | 0.317 / 1.0 |
| R4 − R3 | +0.0169 | 7/6/2 | 0.311 / 1.0 | +0.0181 | 8/7/0 | 0.524 / 1.0 |
| R2 − R0 | −0.0240 | 5/8/2 | 0.294 / 1.0 | −0.0344 | 5/9/1 | 0.363 / 1.0 |
| R4 − R0 | −0.0098 | 6/9/0 | 0.609 / 1.0 | −0.0199 | 5/10/0 | 0.599 / 1.0 |

（完整效应量/CI 见 `docs/evidence/codex_repair_multiseed_stats.json`）

**核心结论：5 seeds 下没有任何预设对比通过显著性检验（Holm 后全为 1.0），且方向多为负；
R0 无图基线均值最高。单 seed 2024 上 R2−R0 的 +0.031 在 5 seed 下反转为 −0.024（5/8/2）。
→ 目前没有证据支持"逐频段动态图 / top-10 稀疏 / 时序约束 / 频段门控"带来正增益。**

## 结果 3：其它实验

| 实验 | seeds | acc | macro-F1 | 说明 |
|---|---|---|---|---|
| 默认主配置（gate + 稠密图） | 2024–2026 | 0.5155 ± 0.0951 | 0.4116 ± 0.1195 | 3 seeds（per-seed acc [0.5022, 0.5333, 0.5111]） |
| R3 λ=1 | 2024 | 0.5378 | 0.4412 | 单 seed |
| R3 λ=10 | 2024 | 0.5200 | 0.4228 | 单 seed |
| R3 λ=100 | 2024 | 0.4978 | 0.3876 | 单 seed |
| epoch=30 | 2024 | 0.4667 | 0.3644 | 单 seed |
| epoch=100 | 2024 | 0.5422 | 0.4496 | 单 seed |
| 3-session 默认配置（sessions=1,2,3） | 2024–2026 | 0.5141 ± 0.1029 | 0.4258 ± 0.1340 | 3 seeds |
| 3-session R2 | 2024–2025 | 0.5141 ± 0.1111 | 0.4280 ± 0.1463 | 2 seeds |
| 3-session R3 | 2024 | 0.5052 | 0.4240 | 1 seed |
| 3-session R4 | 2024 | 0.5185 | 0.4348 | 1 seed |

## 关键发现

1. **R3 ≈ R2 仍是空测**：5 个 seed 中 4 个（2024/2026/2027/2028）的 `predictions.npy`
   md5 完全相同，仅 seed 2025 略有差别；R3−R2 = −0.0027（0/1/14 平）。
   λ=1e-3 的量级问题（problems.md P2）仍未解决。
2. **多 seed 推翻了单 seed 的"正向"假象**：单 seed 2024 看起来 R2 > R0（+0.031），
   5 seed 被试级配对后 R2 − R0 = −0.024（5/8/2，p=0.29，Holm=1.0），R0 反而是最高均值。
3. **λ 扫描（单 seed 2024）**：λ=1 → 0.5378（略高于 R2 0.5333），λ=10 → 0.5200，
   λ=100 → 0.4978；与旧截断版方向一致：加大 λ 掉点，没有发现 λ 的"甜点"。
4. **epoch 预算（单 seed 2024，P12）**：E30 0.4667 < E60 0.5022 < E100 0.5422，
   提示 60 epoch 可能欠训练，但只有单 seed，需多 seed 确认。
5. **3-session**：默认配置 3 seeds 为 0.5141/0.4258，与 session 1（0.5155/0.4116）接近；
   R2/R3/R4 的 3-session 数据只有 1–2 seeds。
6. **R4（gate）** 相对 R3 为正（+0.0169，7/6/2）但不显著（p=0.31，Holm=1.0）。

## 产物

| 类型 | 路径 |
|---|---|
| 队列脚本 | `code/experiments/queue_badgformer_codex_repair_multiseed.sh` |
| 统计脚本 | `scripts/analyze_codex_repair_results.py` |
| 统计 JSON | `docs/evidence/codex_repair_multiseed_stats.json` |
| 队列日志 | `logs/badgformer/queue_codex_repair_multiseed.log` |
| 单任务日志 | `logs/badgformer/BADGFormer-*-codex_repair_seed*.log`（35 个新目录） |
| 结果目录 | `results/SEED_LOSO/BADGFormer-*-codex_repair_seed*/`（共 40 个：35 新 + 5 前序） |

## 未验证 / 风险

- λ 扫描、E30/E100、绝大多数 3-session 只有单 seed，不能做显著性或方向性结论。
- 多重比较校正只覆盖 R0–R4 的 6 个预设对比；其它对比（默认配置、3-session 等）未校正。
- 被试级均值 ± 标准差基于"多 seed 被试内平均"后的 15 个被试值；不能当 5×15=75 个独立样本。
- 所有结果基于 SEED session 1（3-session 除外），未做 SEED-IV / stimulus-holdout。
- `problems.md` 的 P2/P4/P9/P12 仍未解决（P12 有初步信号：100 epoch > 60 epoch，单 seed）。
