# problems.md — 待决策问题清单（交给 Codex 处理）

> 目的：把目前**已经确认的事实**和**尚未解决的问题**分开摆清楚，方便外部方案（Codex）
> 直接针对问题给处置意见，而不是重新讨论已经证伪的东西。
>
> 写作规则：每条都给出代码位置 / 数值 / 产物路径；**不知道的写"不知道"**，
> 不把推测写成结论。日期时间均为北京时间。

- 生成日期：2026-12-09
- 对应提交：`ad7a275`（tag `archive-2026-12-9-1132`）＋本轮扫描结果
- 相关文档：`questions.md`（与 Codex 原方案的逐条差异）、`CHANGELOG.md`（每轮改动与原因）、
  `docs/protocol_v2.md`（协议）、`docs/project_plan_2026-12-06.md`（计划书）

---

## 0. 背景与当前进度（一句话版）

严格 source-only LOSO 协议已落地；LibEER 两个基线（DGCNN / RGNN）跑完 80 epoch × 15 折；
BADG-Former 的 R0–R3 单因素消融跑完；图稀疏正则的数学问题已定位并换掉；
**现在卡在"这些差异都不可信"**：单 seed、验证集太小、数据被截断、时序正则是空测。

### 已完成的关键结果

| 项目 | 结果 | 产物 |
|---|---|---|
| LibEER-DGCNN strict | 窗口 acc 0.4713 ± 0.1567 / F1 0.3907 ± 0.1969 | `results/SEED_LOSO/LibEER-DGCNN_protocolv2_seed2024/` |
| LibEER-RGNN strict | 窗口 acc 0.4790 ± 0.1070 / F1 0.3754 ± 0.1171 | `results/SEED_LOSO/LibEER-RGNN_protocolv2_seed2024/` |
| LibEER-DGCNN legacy | 窗口 acc 0.6273 / F1 0.5891 | `results/SEED_LOSO/LibEER-DGCNN_seed2024/` |
| R0 无图+等权融合 | acc 0.4844 ± 0.1344 / F1 0.3874 ± 0.1830 | `results/SEED_LOSO/BADGFormer-R0_seed2024/` |
| R1 +逐频段动态图 | acc 0.4533 ± 0.1045 / F1 0.3571 ± 0.1286 | `results/SEED_LOSO/BADGFormer-R1_seed2024/` |
| R2 +硬 top-10 | acc 0.5022 ± 0.1231 / F1 0.4089 ± 0.1753 | `results/SEED_LOSO/BADGFormer-R2_seed2024/` |
| R3 +时序约束 λ=1e-3 | 与 R2 **完全相同** | `results/SEED_LOSO/BADGFormer-R3_seed2024/` |

---

## 1. 已经确认的事实（不需要再讨论）

以下三条都有可复现证据，若与外部方案冲突，请以证据为准，或指出证据本身的错误。

### 1.1 ℓ2,1 作用在 logits 上同样不稀疏

- 概率单纯形上：均匀行 $\lVert a_i\rVert_2=1/\sqrt{62}\approx0.127$，one-hot 行 $=1.000$，
  所以**最小化** ℓ2,1 会把概率行推向均匀。
- logits 上：$\lVert\mathbf 0\rVert_{2,1}=0$ 是最小值，压到 0 后 softmax 仍均匀。
- 合成数据（200 step）与真实 SEED（240 step）两次对照都显示：
  `l21_logits` 的归一化行熵 = **1.0000**（完全均匀），top-10 质量从基线 0.207 **降到** 0.165。
- 证据：`docs/evidence/graph_sparsity_synthetic_20261208_2207.json`、
  `docs/evidence/graph_sparsity_seed_20261209_1026.json`，
  脚本 `scripts/compare_graph_sparsity.py`。
- 代码现状：`code/src/losses/objectives.py:graph_sparsity_l21` 保留为**对照项**，
  文档已写明它不是稀疏正则。

### 1.2 严格协议下两个官方基线都只有 ≈0.47

- 同上表。3 类随机水平 0.333。
- 与 legacy（`val=test`）的 DGCNN 0.6273 差约 15 个百分点，**来源未分解**（见 P5）。

### 1.3 R3（λ=1e-3）是空测，不是"时序约束无效"

- R3 与 R2 的 `predictions.npy` **md5 相同**（`5298e114…`），
  `adjacency.npy` md5 不同（`f156268c…` vs `27d413f6…`），
  折 1 第 60 epoch 训练 loss 仅差第 4 位小数（0.3059 vs 0.3056）。
- 原因：`graph_temporal_smoothness` 实测 ≈ 2.7e-3，乘 λ=1e-3 后 ≈ **2.7e-6**，而 CE 在 0.3–1.0。
- 强度扫描（λ=1/10/100）结果见 P2。

---

## 2. 问题清单

### P1【实现/数据】DE 缓存把所有 trial 截断到最短长度（最长 trial 丢约 21%，平均丢失未统计）

- **类型**：数据管线缺陷，影响所有 BADG-Former 结果
- **现象**：缓存 `X=(675, 185, 62, 5)`，而 `seed_dataset.py` 文档写的是 `T=235`。
- **证据**（用 `scipy.io.whosmat` 扫全部 675 个 trial 的采样点数，不加载数据）：
  - `code/src/data/seed_dataset.py:103-105`：
    `t_min = min(x.shape[0] for x in X); X = [x[:t_min] for x in X]`
  - 采样点数 min/median/max = **37001 / 47001 / 53001**，对应窗口数 **185 / 235 / 265**。
    （所以 `seed_dataset.py` 文档里的 `T=235` 只是中位数，最长 trial 其实是 265 窗。）
  - 统一截断到 `t_min=185` 后：**窗口总量只剩 81.8%**（丢掉 18.2%），
    **只有 6.7% 的 trial 完全没被截断**；中位 trial 丢掉 21.3%，最长 trial 丢掉 30.2%。
  - 结论：这不是"轻微截断"，而是**近两成数据被系统性丢弃，且丢弃比例随 trial 长度变化**。
- **已做处理**：无。仅在 CHANGELOG 与实验记录里标注为未修。
- **影响范围**：`results/SEED_LOSO/BADGFormer-*`（R0–R3、R3 强度扫描）全部。
  LibEER 基线走自己的 `de_lds` 管线，**不受影响**。
- **候选方案**：
  1. **padding + 时间 mask**：collate 时按 batch 内最长补零，模型里用 mask 做 masked mean；
     改动点：`TrialDataset` + `collate_fn` + `BADGFormer.forward` 的时间聚合。
     风险：GCN 与动态图会看到补零窗口，需要在图构建前就 mask 掉。
  2. **固定长度随机裁剪**：训练时每个 trial 随机取 185 窗口，测试时对同一 trial 多次裁剪取平均。
     风险：`protocol_v2` 要求"训练窗口只能聚合回所属 trial"，多次裁剪平均属于合法聚合，但
     需要在方法里说明。
  3. **按长度分层**：只用 ≥185 窗口的 trial（丢弃短的），保证不截断。
     风险：丢样本，且会系统性丢掉"试次短"的被试。
- **需要 Codex 回答**：
  - 在"窗口必须聚合回 trial"的约束下，方案 1 的 mask 应该加在图构建之前还是只在 pooling 时？
  - 方案 2 的多次裁剪平均，会不会被视为 test-time augmentation 而需要单独消融？
  - 有没有更符合 SEED 惯例的做法（例如官方预处理本身就是固定 47001 点）？

### P2【设计/量纲】图时序约束的惩罚量纲错误，λ 的物理意义不明

- **类型**：正则项设计缺陷
- **现象**：λ=1e-3 时该惩罚 ≈ 2.7e-6，等于没有；λ=1/10/100 扫描结果如下。

  | λ | acc | macro-F1 | 归一化行熵 | top-10 质量 |
  |---|---|---|---|---|
  | 0（=R2） | 0.5022 ± 0.1231 | 0.4089 ± 0.1753 | 0.8238 | 0.571 |
  | 1 | 0.5067 ± 0.1255 | 0.4105 ± 0.1702 | 0.8469 | 0.542 |
  | 10 | 0.4578 ± 0.1095 | 0.3552 ± 0.1605 | 0.8376 | 0.580 |
  | 100 | 0.4711 ± 0.1272 | 0.3692 ± 0.1736 | 0.7410 | 0.693 |

  逐被试对比 λ=1 vs R2：acc 均值差 **+0.0044**，胜/负/平 **4/2/9**，跨度 −0.200…+0.133；
  macro-F1 均值差 +0.0016，4/2/9。即 λ=1 也基本没有产生可测差异。
  λ=10 vs R2：acc 均值差 **−0.0444**，胜/负/平 **0/5/10**（没有任何被试变好，5 个变差）；
  λ=100 vs R2：acc 均值差 **−0.0311**，胜/负/平 **4/5/6**。
  **扫描结论**：λ 从 0→1→10→100，归一化行熵 0.824→0.847→0.838→0.741（图越来越尖），
  acc 0.502→0.507→0.458→0.471。**λ 越大图越稀疏，但没有一档超过 λ=0（=R2），
  且 λ=10/100 都低于 R2。**单 seed 下这只能算"未发现收益、且强约束有掉点风险"。

- **证据**：`code/src/losses/objectives.py:144-149`，
  `diff.pow(2).mean()` 对 $C^2=3844$ 个元素取平均；在 R2/R3（硬 top-k，k=10）里
  非零差异只落在 $k\cdot C=620$ 个位置，其余为 0，所以数值被稀释约 6 倍。
- **候选方案**：
  1. 改成**只在支撑集上平均**：`(diff² * support_mask).sum() / support_mask.sum()`；
  2. 改成**相对量**：`diff² / (a[:, :-1]² + eps)`，即相邻窗的相对变化率；
  3. 换成**分布距离**：相邻窗 `a_learn` 行的 JS 散度或 Hellinger 距离；
  4. 保留 Frobenius，但把 λ 重新标定到"占 CE 的 1%–10%"再扫。
- **需要 Codex 回答**：
  - 时序"拓扑抖动"应该用什么量度量（Frobenius / JS / 边集 Jaccard）？
  - λ 是否应该按"占 CE 的比例"来设，而不是固定常数？
  - 如果 λ 一大就掉点，是否应该承认"时序约束无益"并作为负结果保留？

### P3【表述】"稀疏"这个 claim 现在靠什么支撑

- **类型**：论文表述与实现一致性
- **现象**：R2 用的是**硬 top-k 掩码**（`graph_topk=10`，结构约束），不是软正则；
  `--sparse-mode topk_tail` 只是默认值，实际 R0–R3 里 `lambda_sparse=0`。
- **证据**：`code/src/models/graph_builder.py` 中 `graph_topk>0` 分支先 topk 掩码再 softmax；
  `results/.../R2_seed2024/metrics.json` 的 `config.lambda_sparse=0.0`、`graph_topk=10`。
- **已知的度量口径问题**：`adjacency.npy` 是"每折测试集首个 batch 的均值图"再跨折平均，
  是**平均图**，不能用来数"每条边是不是 k 条"（见 P7）。
- **需要 Codex 回答**：
  - 论文里应该写"固定 k 邻居的结构约束"还是"学习到的稀疏图"？
  - 只有结构约束、没有稀疏正则，是否需要在方法里额外说明？

### P4【统计/协议】内层验证只有 45 个 trial，选出的 epoch 极不稳定

- **类型**：模型选择噪声
- **现象**：每折从源被试轮换留 1 个做验证（`train_loso.py:176-181`），
  验证集 45 个 trial；R0–R2 选出的 `best_epoch` 跨度分别是 6–57、6–53、7–56。
- **证据**：各 `metrics.json` 的 `per_subject[*].best_epoch`。
- **候选方案**：
  1. 固定 epoch（放弃协议要求的验证集，但需要说明理由）；
  2. 留 2 个源被试做验证（验证集 90 trial，训练被试降到 12）；
  3. 内部重复划分 R 次取平均（代价 ×R）；
  4. 用 source-only 的固定验证集（不随折轮换），减少折间方差但引入"验证被试固定"的偏差。
- **需要 Codex 回答**：
  - `protocol_v2` 只要求"验证集从源被试固定划分"，没规定大小；45 个 trial 是否已经足够？
  - 轮换验证被试 vs 固定验证被试，哪个更符合"source-only"的严格解释？

### P5【协议解释】严格协议与 legacy 相差 15 个百分点，来源未分解

- **类型**：实验归因
- **现象**：同模型同数据，DGCNN legacy 0.6273（窗口级、`val=test`）vs strict 0.4713（窗口级）。
- **未分解的因素**（这 15 点差距发生在**同一个 LibEER 管线内部**，至少 3 个）：
  1. `val=test`（用测试集选 checkpoint）；
  2. session 选择（LibEER 默认 `sessions=[1]`，严格脚本也用 1，未做全 session 对照）；
  3. 每折是否留出独立验证被试（strict 版 13 训练 / 1 验证 / 1 测试，legacy 版 14 训练 / `val=test`）。
- **另一个独立问题**：BADG-Former 用的是本仓库 `seed_dataset.py` 的 DE 管线，
  与 LibEER `de_lds` **不同**，所以 BADG-Former 的数字与 LibEER 基线**不能横向比较**；
  这不属于上面 15 点差距的成因，但会影响"我们的方法 vs 基线"的表述。
- **候选方案**：做 2×2 分解实验（strict/legacy × 窗口/试次），以及用同一特征管线重跑一次基线。
- **需要 Codex 回答**：
  - 是否应该先复现 LibEER 论文里的 **subject-dependent** 数字（同被试训练测试）来确认管线正确，
    再谈跨被试？如果连 subject-dependent 都复现不出来，说明管线有问题，而不是协议问题。

### P6【统计】单 seed，R0/R1/R2 的差异不可判定

- **类型**：统计功效不足
- **现象**：逐被试配对差 R1−R0 = −0.031（胜/负/平 5/5/5），
  R2−R1 = +0.049（6/5/4），R2−R0 = +0.018（4/4/7）；
  单被试差值跨度 +0.27 / −0.20。
- **已有计划**：3 seeds（2024/2025/2026）× 4 档，被试级配对 Wilcoxon + Holm 校正。
- **需要 Codex 回答**：
  - 3 seeds 是否足够？还是应该 5 seeds？
  - 多种子在被试内平均后再做被试级检验，这个统计单元处理是否正确？
  - 每档 15 个被试、3 seeds，最小可检测效应大概多少（能不能给出功效分析的口径）？

### P7【度量口径】`adjacency.npy` 不能用来证明"稀疏"

- **类型**：产物定义
- **现象**：该文件是 `a.mean(dim=(0,1))`（对一个 batch 求均值）再跨折累加平均，是**平均图**。
  在平均图上，行熵与 top-k 质量只能看方向（R1 0.9303/0.389 → R2 0.8238/0.571），
  不能数"每条边是不是 k 条"。
- **需要 Codex 回答**：
  - 应该额外记录哪些**逐实例**指标来支撑稀疏性 claim（行熵分布、支撑集大小分布、边集 Jaccard）？
  - 这些指标应该在训练集还是测试集上统计？

### P8【表述】R0 有 5268 个"未使用"参数

- **类型**：参数量口径
- **现象**：`BADGFormer(use_graph=False)` 仍保留 `TriFactorGraph` 的
  `node_emb/feat_mlp/alpha/logit_scale`，总参数 394,340，其中 5,268 个不参与前向；
  R0 有效参数 389,072。
- **需要 Codex 回答**：论文参数表报"总参数"还是"有效参数"？是否应该给 R0 单独建一个无图模型？

### P9【协议/实现】当前**完全没有**特征归一化

- **类型**：协议实现
- **现象**：`build_cache` 明确不做 per-trial z-score（注释说会掉 20 个点），
  训练时也没有 source-only 的 per-channel z-score；DE 原始值直接进 GCN（1 维输入）。
- **协议要求**：`protocol_v2.md` 只写"目标被试不参与归一化"，没有规定"要不要归一化"。
- **需要 Codex 回答**：
  - 是否应该加 **source-only** 的按 (通道, 频段) z-score（统计量只来自训练被试）？
  - 不加归一化时，跨被试的 DE 绝对功率差异会被模型当成类别信号，这是不是跨被试性能低的原因之一？

### P10【实现】`train_loso_seg.py` 与 `train_loso.py` 不一致

- **类型**：代码一致性
- **现象**：`train_loso_seg.py`（分段训练）没有稀疏/时序损失，也没有内层验证选 epoch；
  两个入口的训练逻辑已经分叉。
- **需要 Codex 回答**：分段实验是否还需要？如果不需要，应该删掉还是标注为 legacy？

### P11【数据】SEED-IV 尚未上传；session 选择未定

- **类型**：外部确认与协议歧义
- **现象**：`/root/autodl-tmp/SEED-IV` 不存在；SEED 只用 session 1（与 LibEER 默认对齐），
  但 `protocol_v2.md` 没写清楚是"session 1"还是"全 3 session"。
- **需要 Codex 回答**：主表用 session 1 还是三 session 平均？跨 session 作为稳健性实验是否足够？

### P12【设计】训练预算 60 epoch 没有依据

- **类型**：超参选择
- **现象**：R0–R3 统一 60 epoch，来源是早先的 `queue_badgformer_stages.sh`（ERM 用 80、Reg/Full 用 60）。
  R0/R1/R2 的 `best_epoch` 中位数分别是 25/18/27（范围 6–57），60 epoch 大概率够，但没有验证过"再训练会不会更好"。
- **需要 Codex 回答**：统一预算应该按"所有档位都不早停"来定，还是按"验证集最优 epoch 的分布"来定？

---

## 3. 复现环境

```bash
# 主环境（BADG-Former）
python --version          # 3.10
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.1.2+cu118 True

# LibEER 环境
conda run -n eeg_libeer python -c "import torch; print(torch.__version__)"      # 1.13.0+cu117

# 数据
ls /root/autodl-tmp/SEED/Preprocessed_EEG | wc -l      # 49（45 个被试文件 + label/namefile_list/readme/short_name）
ls -lh /root/autodl-tmp/SEED/cache/seed_de_1s.npz      # 131 MB, X=(675,185,62,5)
```

复现 R0–R3：

```bash
cd project_for_C
nohup bash code/experiments/queue_badgformer_R0_R3.sh > logs/badgformer/queue_R0_R3.log 2>&1 &
```

复现时序强度扫描（λ=1/10/100）：

```bash
for L in 1 10 100; do
  OUT=$PWD/results/SEED_LOSO/BADGFormer-R3-L${L}_seed2024 EPOCHS=60 L_TEMPORAL=$L \
    bash code/experiments/run_badgformer_seed.sh --graph-topk 10 --band-fusion mean \
    > logs/badgformer/R3_L${L}_seed2024.log 2>&1
done
```

---

## 4. 希望 Codex 给出的东西（按优先级）

1. **P1 的处置方案**：数据截断怎么修，mask 加在哪一层。这一条不定，后面所有 BADG-Former 数字都要重跑。
2. **P2 的处置方案**：时序约束用什么度量、λ 怎么标定；若判定无效，请明确说"作为负结果保留"。
3. **P5 的归因方案**：15 点差距怎么分解，是否先做 subject-dependent 复现来验证管线。
4. **P4/P6 的统计方案**：验证集大小、seed 数量、检验方法的具体口径（含功效分析）。
5. **P3/P7/P8 的表述口径**：稀疏、参数量、图统计各自该怎么写进论文。

---

## 5. 不要做的事（避免重复劳动）

- 不要再提出"把 ℓ2,1 从概率移到 logits"——已用合成数据与真实数据双重证伪，见 §1.1。
- 不要用 `adjacency.npy` 论证"每条边恰好 k 条"——它是平均图，见 P7。
- 不要把 legacy（`val=test`）的 0.6273 当作跨被试成绩——见 §1.2 与 P5。
- 不要声称 R3 证明了"时序约束无效"——λ=1e-3 是空测，见 §1.3。

---

## 6. 附：线性基线复核（2026-12-09 21:5x，回应外部评审对 §3 诊断 2 的质疑）

外部评审指出两处问题，经复核**均成立**，原诊断需要更正：

1. **三 session 的 0.5748 是"用测试集挑 C"得到的**。原探针在 session 1/2/3 上都用了固定
   C=0.01 并直接看测试结果，属于泄漏。改为"每折从源被试内部留 2 个选 C"后
   （`scripts/linear_probe_baseline.py`，C 网格 1e-4…100），数字明显下降。
2. **缓存确实包含三个 session**（这条质疑不成立，已核验）：`seed_de_1s.npz` 有
   675 个 trial、45 个文件、session 分布 **225/225/225**、标签 225/225/225、
   无 NaN/Inf，见 `docs/evidence/dataset_manifest.json`。

### 复核后的线性基线（trial 平均 DE，310 维，LOSO，内层 2 源被试选 C）

| 分类器 | session 1 | 三 session |
|---|---|---|
| Majority | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 |
| LogisticRegression | 0.5200 ± 0.1407（F1 0.4359） | 0.5037 ± 0.1132（F1 0.4419） |
| LinearSVM | 0.5111 ± 0.1325（F1 0.4088） | 0.5378 ± 0.1423（F1 0.4785） |

### 与 R2（acc 0.5022 / F1 0.4089）的逐被试比较（session 1）

| 对比 | acc 均值差 | 胜/负/平 | Wilcoxon p | F1 均值差 | Wilcoxon p |
|---|---|---|---|---|---|
| LogReg − R2 | +0.0178 | 8/7/0 | 0.460 | +0.0270 | 0.978 |
| LinearSVM − R2 | +0.0089 | 9/5/1 | 0.637 | −0.0002 | 0.890 |

**更正后的结论**：线性探针与 R2 **在统计上无法区分**（+1.8 点，p=0.46），
不是原来说的"深度模型跑不赢线性探针"。原来的强表述来自 C 选择不当，已撤回。

**但这仍然意味着**：一个只看试次平均的线性模型就能达到与整个 BADG-Former 相同的水平，
所以任何"图结构带来提升"的主张都必须先证明能超过这个 sanity floor。

### 仍然成立的结论

- **归一化**：内层选 C 后，session 1 上标准化与不标准化只差 0.9–1.3 个点
  （LogReg 0.5200 → 0.5289；LinearSVM 0.5111 → 0.5244），而配对差标准差约 0.13–0.14，
  这点差异完全在噪声内。**结论：这批数据既不能支持"归一化有助"也不能支持"归一化有害"，
  只能降级为消融项**；原"z-score 略有害"的说法撤回。
- 三 session 对线性探针没有稳定收益（LogReg 0.5200→0.5037，LinearSVM 0.5111→0.5378，
  一降一升），所以"加 session 一定更好"也**不能**作为既定结论。
