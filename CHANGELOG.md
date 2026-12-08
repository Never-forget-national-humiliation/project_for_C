# CHANGELOG — 代码改动存档与原因记录

> **全局规则（本项目长期有效，任何人/任何 AI 接手都按此执行）**
>
> 1. 每完成**一轮代码改动**，必须在本文档顶部新增一条记录，不允许事后补写成"当时就打算这么做"。
> 2. 每条记录必须写清五件事：改了什么（文件 → 具体位置）、为什么改、依据是什么（代码行号 / 文献 / 数值 / 实验产物路径）、**哪些部分没有验证**、出问题怎么回滚。
> 3. **不确定就写"不知道"或"未验证"**。禁止编造、禁止把推测写成结论、禁止用"一般认为"代替证据。
> 4. 每条记录必须对应**一个 Git 提交**；提交信息就用北京时间，格式 `YYYY-M-D-HH:MM`（例：`2026-12-8-22:07`），本文档条目标题与提交信息一致，方便 `git log` 双向溯源。
> 5. 只记录**真实发生**的改动。计划中的、跑失败的、只在本地试过没进仓库的，单独写在"未落地"栏，不写成已完成。
> 6. 实验结论类改动（换正则、换损失、换协议）必须附上**可复现命令**和**产物路径**，否则视为未验证。

**约定**：日期时间为北京时间（UTC+8）。Git 引用（分支 / tag）不能含 `:`，如需打 tag 用 `archive-2026-12-8-2207`。

---

## 2026-12-8-22:10 · 稀疏正则从 ℓ2,1 改为可验证的 top-k 尾部 / 熵，并加入对照实验

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-8-22:10`）
- **触发**：Codex 方案的 fix 3 要求"把 ℓ2,1 从 softmax 概率移到 softmax 前的 logits"，我在 `questions.md` Q1 判断这不成立，需要给出可复现证据，并把真正能稀疏的惩罚实现出来。

### 改动

| 文件 | 改动 |
|---|---|
| `code/src/losses/objectives.py` | 重写 `graph_sparsity_l21` 的文档，明确它是**对照项、不是稀疏正则**；新增 `graph_entropy`、`graph_topk_tail_mass`、统一入口 `graph_sparsity_penalty(mode, a_logits, a_learn, k)` |
| `code/src/training/train_loso.py` | 新增 `--sparse-mode {l21_logits,l21_probs,entropy,topk_tail}`（默认 `topk_tail`）与 `--sparse-k`（默认 10）；损失项改走 `graph_sparsity_penalty`；`graph_topk>0` 且 `topk_tail` 时打印"惩罚恒为 0"警告 |
| `scripts/compare_graph_sparsity.py` | 新增对照脚本：同一模型/数据/优化器下比较 6 种配置，输出归一化行熵、支撑集、top-k 质量、row-max、`logit_scale`、评估准确率 |
| `questions.md` | Q1/Q3 补充实测数据与结论（原判断保留，增加证据行） |
| `docs/evidence/graph_sparsity_synthetic_20261208_2207.json` | 本轮对照实验原始结果（`results/` 被 `.gitignore` 排除，故复制归档） |

### 原因（依据）

1. **概率单纯形上 ℓ2,1 的最小值点是均匀分布**：行和为 1 时，均匀行 $\lVert a_i\rVert_2=1/\sqrt{62}\approx0.127$，one-hot 行 $=1.000$。最小化它 → 均匀，与稀疏相反。
2. **logits 上最小化同样不是稀疏**：$\lVert \mathbf{0}\rVert_{2,1}=0$ 是最小值，把 logits 压到 0 后 softmax 仍是均匀分布。
3. **硬 top-k 已固定支撑集**：`graph_builder.py` 的 `graph_topk>0` 分支先用 `topk` 掩码再 softmax，支撑集大小由 k 决定，ℓ2,1 在 logits 上无法再改变稀疏度；而可学习的 `logit_scale = exp(·)` 可以无限增大来抵消缩小 logits 的惩罚，形成退化竞争。

### 证据（合成数据，200 step，seed 2024，6 配置）

```text
none        λ=0    H_norm=0.9932  supp=28.80  top10=0.2107  maxp=0.0262  scale=2.85
hard_topk10 λ=0    H_norm=0.5557  supp= 9.99  top10=1.0000  maxp=0.1179  scale=2.91
l21_logits  λ=0.1  H_norm=1.0000  supp=29.74  top10=0.1620  maxp=0.0163  scale=2.68
l21_probs   λ=0.1  H_norm=0.9996  supp=29.81  top10=0.1743  maxp=0.0185  scale=2.50
entropy     λ=0.1  H_norm=0.0923  supp= 2.12  top10=0.9988  maxp=0.8617  scale=3.45
topk_tail   λ=0.1  H_norm=0.1841  supp= 3.41  top10=0.9888  maxp=0.7509  scale=3.30
```

- `l21_logits` 的相对变化：ΔH = **+0.0068**（更均匀）、Δsupp = **+0.94**（更稠密）、Δtop10 = **−0.049**。方向与 Codex 的"稀疏化"目标**相反**。
- `l21_logits` 在 λ=0.1 与 λ=0.5 下指标完全相同（H_norm 都是 1.0000），说明惩罚已被 `logit_scale` 抵消，梯度不再影响图结构。
- 复现命令：
  ```bash
  cd project_for_C
  OMP_NUM_THREADS=4 PYTHONPATH=code python scripts/compare_graph_sparsity.py \
      --source synthetic --steps 200
  ```

### 未验证 / 风险（必须坦白）

- **只跑了合成数据、1 个 seed、200 步**。它只能证明"正则的稀疏方向"，**不能**证明在 SEED LOSO 上哪个准确率更高。合成任务的评估准确率（0.467–0.500）没有统计意义（30 个样本），不构成精度结论。
- **真实 SEED 上的对照尚未跑**：需要 `$DATA_ROOT/SEED/cache/seed_de_1s.npz`，本轮结束时缓存仍在构建（`logs/cache_build_20261208.log`）。
- **`entropy` 会把图塌缩到约 2 条边/行**（supp=2.12），可能是单 hub 塌缩，未必是想要的"每电极 10 邻居"语义。**`topk_tail` 也不保证恰好 k 条边**（k=10 时实测 supp=3.41），它只是把质量压到 top-k 内。若论文声称"最多 k 个邻居"，必须用**硬 top-k**，不能只靠软惩罚。这一点尚无实验区分"塌缩是否伤害性能"。
- `support_at_uniform`（$a_{ij}>1/62$ 的个数）只是代理指标，对尖峰分布会低估真实支撑集。
- 默认值改成 `topk_tail` 是**待验证的临时选择**，不是已证明的最优配置；R2 消融会给出最终结论。

### 回滚

```bash
git revert <本轮提交哈希>    # 或 git checkout <上一提交> -- code/src/losses/objectives.py code/src/training/train_loso.py
```

---

## 2026-12-8-22:01 · protocol v2 严格基线 / 试次级评估 / Stage 3 前三项修复（补记）

- **提交**：`a50ae753bf4a17f6c272691614a93f99761ea3cb`
- **说明**：本条为**事后补记**（该轮提交时还没有本文档，规则从此轮之后开始生效）。内容依据 `git show a50ae75 --stat`、`questions.md` Q1–Q12、`docs/protocol_v2.md` 与当轮终端输出，未重新运行实验。

### 改动

| 文件 | 改动 | 原因 |
|---|---|---|
| `code/src/models/badgformer.py` | 增加 `node_proj`，时间分支不再对 62 电极取均值 | Codex fix 1：原实现对通道取均值，图分支近似恒等，等于图没起作用 |
| `code/src/models/graph_builder.py` | 先验图 `np.clip(prior, 0, None)`；新增 `logit_scale` | Codex fix 2/4：`abs` 会把负相关翻成最强正边；温度让可学习图不近似均匀 |
| `code/src/losses/objectives.py` | ℓ2,1 改作用到 `a_logits` | 按 Codex fix 3 原文实现（后续见 22:10 条已判定该修复方向错误） |
| `code/src/training/train_loso.py` / `train_loso_seg.py` | 稀疏项读 `a_logits`；`train_loso_seg` 的 model 名不再写死 | 与上面配套；写死字符串会污染结果元数据 |
| `code/experiments/run_libeer_dgcnn_protocolv2.sh`、`run_libeer_rgnn_protocolv2.sh` | 新增严格 LOSO 入口 | 原 LibEER 用 `val=test`，指标不可用于跨被试结论 |
| `scripts/eval_libeer_trial_level.py` | 窗口 logits 聚合到试次级指标 | `protocol_v2` 主指标要求 trial-level macro-F1 |
| `code/experiments/patches/libeer_protocolv2.patch` + `README.md` | LibEER 协议补丁与复现说明 | `code/baselines/` 只读，改动不能直接提交，需要可复现补丁 |
| `questions.md` | Q1–Q12 | 记录与 Codex 方案的差异及依据 |

### 依据

- `docs/protocol_v2.md`：目标被试不得进入训练/验证/归一化/早停。
- LibEER `config/setting.py` 原 `seed_sub_independent_leave_one_out_setting` 的 `val=test` 回退；补丁新增 13 训练 / 1 源验证 / 1 目标测试。
- 严格协议下 DGCNN 结果：窗口 acc 0.4713±0.1567、F1 0.3907±0.1969；试次 acc 0.4711±0.1642、F1 0.3896±0.2057（`results/SEED_LOSO/LibEER-DGCNN_protocolv2_seed2024/`）。legacy 协议为 acc 0.6273 / F1 0.5891，差距见 `questions.md` Q5。

### 未验证 / 风险

- fix 3 的实现已知方向错误（见上一条），该提交里的 `graph_sparsity_l21` 不能作为"稀疏正则"宣称。
- 严格协议只跑了 DGCNN 1 个 seed；RGNN 80 epoch 当时仍在跑。
- 参数量由 0.265M 变为 0.394M（Q11），论文中任何"轻量"表述需按新数值改写。

### 回滚

```bash
git revert a50ae753bf4a17f6c272691614a93f99761ea3cb
```

---

## 未落地（不计入已完成）

- `Stage 3 R0–R3` 单因素消融：尚未开始。
- 真实 SEED 上的 `l21 vs entropy vs topk_tail` 对照：等待 DE 缓存构建完成。
- fix 3 的"是否塌缩成 hub 会伤性能"：**不知道**，需 R2 实验区分。
