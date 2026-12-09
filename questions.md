# questions.md — 与 Codex 方案的差异、修正与待验证点

> 目的：记录我对 Codex 方案（`docs/project_plan_2026-12-06.md`、`docs/protocol_v2.md`、`docs/diagnosis_report.md`）中**不认同、需要修正、或目前无法验证**的地方。
>
> 原则：
> - 只写“与 Codex 方案不同”的点；
> - 每条给出依据（代码位置、数值、实验产物）；
> - 不知道的明确写“不知道”，不把推测写成结论；
> - 方案作者是谁（包括 ChatGPT 6.2 sol）不作为正确性证据，只作为待检验假设。

日期：2026-12-08（最后更新 2026-12-09）

> 说明：本文档只记录"与 Codex 方案不同"的点。
> **尚未解决、需要外部方案给处置意见的问题，集中在 `problems.md`。**

---

## 0. 摘要

| ID | 差异点 | 类型 | 状态 |
|---|---|---|---|
| Q1 | ℓ2,1 改到 logits 上仍然不鼓励稀疏 | 数学分歧 | 已实测确认方向相反（合成数据）；SEED 待验证 |
| Q2 | 原文 `transpose(1,2).reshape` 的维度顺序有问题 | 实现细节 | 已按正确形状实现 |
| Q3 | 温度系数只能锐化，不能真正稀疏 | 部分修复 | 已加熵/top-k 惩罚，SEED 对照待跑 |
| Q4 | 先验图 `clamp(min=0)` 与“保留符号”是两种方案 | 设计选择 | 待消融 |
| Q5 | strict vs legacy 的差距远大于 2–5 点，但不能全部归因于 `val=test` | 实验证据 | 待分解 |
| Q6 | 内层验证用 1 个还是 2 个源被试 | 协议选择 | 待消融 |
| Q7 | `protocol_v2` 没有明确 session 1 还是全 3 session | 协议歧义 | 不知道 |
| Q8 | trial-level 指标是窗口 logits 后聚合，不是 trial-level 训练 | 协议解释 | 待确认 |
| Q9 | LOSO 下每折只有一个测试被试，`SubMetric` 是否必要 | 解释差异 | 低风险 |
| Q10 | 诊断报告提到的 22 个变体与 predictions 当前不存在 | 产物缺失 | 无法执行 |
| Q11 | 修 fix 1 后参数量从 0.265M 变为 0.394M | 口径变化 | 需更新论文 |
| Q12 | 早上 4 小时实验是旧协议，不是 Codex 协议 | 过程记录 | 仅作 legacy 参考 |

---

## Q1. ℓ2,1 改到 logits 上仍然不鼓励稀疏

**Codex 原文（`docs/diagnosis_report.md` §4.1）**

> ℓ2,1 作用在 softmax 行上，**奖励均匀**，与“稀疏”目标相反 → 作用在未归一化的 logits 上。

**我的判断**

- 前半句成立：对概率行，均匀分布 ℓ2,1 更小，最小化会奖励均匀。
- 但“改到 logits 上”并不能保证稀疏：全零 logits 的 ℓ2,1 = 0，是最小值；最小化 logits 的 ℓ2,1 会把 logits 推向 0，softmax 又变回均匀。

**依据（数值例子）**

```text
softmax 行:
  uniform  L21 = 0.1270
  one-hot  L21 = 1.0000

logits:
  zero     L21 = 0.0000
  sharp    L21 = 5.0606

softmax 熵:
  zero     = 4.1271
  sharp    = 1.6987
```

**当前代码状态**

- `graph_sparsity_l21` 已改为作用在 `a_logits`（softmax 前）。
- 这只是按 Codex 原文实现，不等于已经实现“稀疏”。
- `objectives.py` 新增 `graph_sparsity_penalty(mode=...)`，可切换
  `l21_logits` / `l21_probs` / `entropy` / `topk_tail` 四种惩罚；
  `train_loso.py` 用 `--sparse-mode`、`--sparse-k` 选择。

**实测证据（2026-12-8，合成数据，200 step，seed 2024）**

脚本 `scripts/compare_graph_sparsity.py`，原始结果
`docs/evidence/graph_sparsity_synthetic_20261208_2207.json`：

```text
none        λ=0    H_norm=0.9932  supp=28.80  top10=0.2107  scale=2.85
hard_topk10 λ=0    H_norm=0.5557  supp= 9.99  top10=1.0000  scale=2.91
l21_logits  λ=0.1  H_norm=1.0000  supp=29.74  top10=0.1620  scale=2.68
l21_logits  λ=0.5  H_norm=1.0000  supp=29.74  top10=0.1620  scale=2.68   ← 与 λ=0.1 完全相同
l21_probs   λ=0.1  H_norm=0.9996  supp=29.81  top10=0.1743  scale=2.50
entropy     λ=0.1  H_norm=0.0923  supp= 2.12  top10=0.9988  scale=3.45
topk_tail   λ=0.1  H_norm=0.1841  supp= 3.41  top10=0.9888  scale=3.30
```

- ℓ2,1 on logits：熵**升到 1.0000**（完全均匀）、支撑集**变大**，方向与"稀疏"相反；
  λ 从 0.1 加到 0.5 指标一动不动，说明惩罚已被可学习温度 `logit_scale` 抵消。
- ℓ2,1 on probs：同样推向均匀（0.9996），证实 Codex 前半句正确、但替代方案同样无效。

**不知道**

- 在真实 SEED LOSO 上，`entropy` / `topk_tail` / `hard_topk` 哪个准确率最好（未跑）；
- 熵最小化把支撑集压到约 2 条边，是否已塌缩成"单 hub"、是否损害性能（未验证）；
- `topk_tail(k=10)` 实测支撑集只有 3.4，**不保证恰好 k 条边**；若论文要写"最多 k 邻居"，
  必须用硬 top-k，这一点需要 R2 消融确认。

**状态**

- "ℓ2,1 on logits 是否仍推向均匀"这一疑问已由合成实验**确认**（是）。
- 真实 SEED 上的方案选择仍未验证；当前 `--sparse-mode topk_tail` 只是临时默认值。

---

## Q2. 原文 `transpose(1,2).reshape` 的维度顺序有问题

**Codex 原文（`docs/diagnosis_report.md` §4.1）**

> 改为 `h.transpose(1,2).reshape(b,t,c*d)` → Linear，或通道注意力池化。

**我的判断**

- 当前 `h` 的形状是 `(B, T, C, d)`。
- `h.transpose(1,2)` 变成 `(B, C, T, d)`；再 `reshape(b,t,c*d)` 会把时间维和通道维的顺序打乱。
- 正确写法应为 `h.reshape(b, t, c * d)`（或 `h.flatten(2)`）。

**依据**

- `code/src/models/badgformer.py` 中 `h` 的形状注释是 `(B,T,C,d)`。
- 合成前向/反向测试通过，`h.reshape(b,t,c*gcn_hidden)` 后接 `node_proj` 可正常训练。

**不知道**

- Codex 原文是否只是笔误，还是它假设了不同的张量布局；
- 但按当前代码布局，直接照抄 `transpose+reshape` 会出错。

**状态**

已按正确形状实现；这是对原文的实现层修正。

---

## Q3. 温度系数只能锐化，不能真正稀疏

**Codex 原文（`docs/diagnosis_report.md` §4.1）**

> 加温度系数 / top-k / 熵正则，让图变尖锐。

**我的判断**

- 温度系数可以让 softmax 更尖，但不产生精确的稀疏结构。
- 当时只加了可学习温度 `logit_scale`；2026-12-8 已补上 `entropy` / `topk_tail` 软惩罚
  与 `graph_topk` 硬掩码两种真正改变结构的机制。
- 合成输入下熵从约 `0.991·ln62` 降到 `0.556·ln62`（仅温度），确实更尖锐，但仍然稠密。

**依据**

- `code/src/models/graph_builder.py` 中 `logit_scale` 初始为 `exp(1.0)≈2.72`。
- 合成输入测量：熵比约 0.556；最大概率均值约 0.121。

**不知道**

- 温度 + top-k 还是温度 + 熵正则更适合 SEED；
- 温度初始值 2.72 是否是合理选择（这是启发式，不是推导出来的）；
- 温度与稀疏惩罚同时存在时会互相抵消多少（ℓ2,1 实验显示 `logit_scale` 确实能抵消惩罚，
  但温度 + 熵/ top-k 尾部是否也有同样问题，未测）。

**状态**

部分修复。`objectives.py` 已提供 `entropy` / `topk_tail` 两种真正能降熵的惩罚，
`train_loso.py` 用 `--sparse-mode` 切换；合成数据上熵比从 0.9932 降到 0.0923（entropy）
和 0.1841（topk_tail），硬 top-k 为 0.5557。真实 SEED 上的对照（R2）尚未跑。

---

## Q4. 先验图 `clamp(min=0)` 与“保留符号”是两种方案

**Codex 原文（`docs/diagnosis_report.md` §4.1）**

> 先验图 `np.abs()` 把 18 条反相关边翻成最强正边 → 保留符号，或 `clamp(min=0)`。

**我的判断**

- 去掉 `np.abs()` 是明确正确的：不能把负相关边当成强正边。
- 我选择了 `np.clip(prior, 0, None)`，即丢弃负相关边。
- 另一种方案是保留符号后做带符号归一化；它保留更多信息，但行归一化可能出现负值/不稳定。

**依据**

- 修改后 prior 负值数量为 0，行和为 1。
- 这是代码事实；不代表 `clamp` 一定优于 signed normalization。

**不知道**

- 保留负相关边是否能在 SEED 上带来更好结果；
- 两种先验处理方式对图分支归因的影响。

**状态**

设计选择；需要消融。

---

## Q5. strict vs legacy 的差距远大于 2–5 点，但不能全部归因于 `val=test`

**Codex 原文（`docs/diagnosis_report.md` §1.2 / §2）**

> 现有对比不公平，差距中至少 2–5 点来自协议差异。
>
> 基线的 62.73 / 67.80 是在测试集上挑出来的最优 epoch。

**我们的实测**

| 协议 | Acc | Macro-F1 |
|---|---|---|
| 旧 LibEER 默认（`val=test`，14 训练被试） | 0.6268 | 0.5891 |
| strict source-only（1 源验证，13 训练被试） | 0.4714 | 0.3905 |

差距约 **15.5 点 acc / 19.9 点 F1**。

**我的判断**

- 这个差距**不能全部归因于 `val=test`**。
- strict 同时改变了：
  1. 从 14 个训练被试变成 13 个（拿掉 1 个源被试做验证）；
  2. checkpoint 从“目标被试最优”变成“源被试验证最优”；
  3. 可能还改变了早停位置。
- Codex 的 2–5 点可能只是对 `val=test` 单项的估计；我们的 15.5 点是多项协议变化的叠加。

**不知道**

- `val=test` 单项贡献多少；
- 1 个源验证被试的选择贡献多少；
- 13 vs 14 个训练被试贡献多少。

**需要的对照**

- 同 13/1 split，但用 test 选 checkpoint；
- 同 14 训练被试，但固定 epoch 或源验证；
- 2 个源验证被试。

**状态**

需要分解实验，不能把 15.5 点全部写成“`val=test` 的偏差”。

---

## Q6. 内层验证用 1 个还是 2 个源被试

**Codex 原文（`docs/diagnosis_report.md` 阶段 2）**

> 给 LibEER 加内层验证集（从 14 个训练被试留 1–2 个做早停/选 epoch），重跑 DGCNN/RGNN。

**我们的选择**

- 用了 **1 个源被试**做验证（`source_indices[0]`）。
- 训练被试数 13。

**我的判断**

- 1 个验证被试简单、可比，但可能噪声很大。
- 实测 strict DGCNN 的 val/test 差距很大，例如 fold 1：val acc 0.59，test acc 0.30；折间 test acc 0.33–0.83。
- 这可能是真实跨被试差异，也可能是单个验证被试选择不稳定。

**不知道**

- 2 个源验证被试是否更稳定；
- 1 个验证被试是否足以代表 13 个源被试的泛化。

**状态**

协议选择；需要 1 vs 2 验证被试的对照。

---

## Q7. `protocol_v2` 没有明确 session 1 还是全 3 session

**Codex 原文（`docs/protocol_v2.md`）**

> 数据集使用 SEED 的 62 通道、五频段 DE 表示。
>
> 外层采用 15 折 LOSO，每次完整留出一个被试。

**现状**

- 当前所有 strict 实验只用 **session 1**。
- 原因：LibEER 的 `seed_sub_independent_leave_one_out_setting` 默认 `sessions=[1]`。
- `docs/repo_notes.md` 也写明：要全 3 个 session 需显式 `-sessions 1 2 3`，且数字与 LibEER README 不可比。

**我的判断**

- `protocol_v2` 没有写清 session 策略，这是一个**协议歧义**。
- 如果主表要“SEED 全量确认”，可能需要全 3 session；如果要对齐 LibEER README，则用 session 1。
- 当前 DGCNN/RGNN strict 结果只能标注为 **SEED session 1 LOSO**。

**不知道**

- Codex 的“SEED 全量确认”是否指全 3 session；
- 主表最终应该用 session 1 还是全 session。

**状态**

需要确认；不能默认当前结果就是全量 SEED。

---

## Q8. trial-level 指标是窗口 logits 后聚合，不是 trial-level 训练

**Codex 原文（`docs/protocol_v2.md`）**

> 主指标是 trial-level macro-F1。
>
> 训练窗口只能聚合回所属 trial，不能跨集合重叠。

**我们的实现**

- LibEER 仍然按 1 秒窗口训练/评估。
- 测试时保存每个窗口的 logits，再按 `trial_id` 平均 logits，得到 trial-level 预测。
- 当前 `trial_metrics.json` 用的是 **logits 平均**，不是多数投票或概率平均。

**我的判断**

- 这满足“窗口聚合回 trial”的字面要求；
- 但它不是 trial-level 训练，也不是 trial-level 划分；它是 post-hoc 聚合。
- 需要明确聚合规则（logits 平均 / softmax 平均 / 多数投票），否则不同实现不可比。

**不知道**

- Codex 是否接受 post-hoc 聚合作为主表 trial-level；
- 哪种聚合规则是预期的。

**状态**

需要确认；当前实现已文档化。

---

## Q9. LOSO 下每折只有一个测试被试，`SubMetric` 是否必要

**Codex 原文（`docs/diagnosis_report.md` 阶段 1/2）**

> 给 LibEER 的 best checkpoint 加 trial 级重评；
> 主表同时报 window-level 与 trial-level 两套指标。

**我们的实现**

- 给 patched `Trainer/training.py` 和 `graphTraining.py` 加了 `SubMetric` / `sub_evaluate`。
- 但在 LOSO 中，每折测试集只有一个被试，`test_sub_label` 全相同；`SubMetric` 的 mean 就是该折的 window accuracy，std 不产生新信息。

**我的判断**

- 在 LOSO 中，逐折结果本身已经是“逐被试结果”；`SubMetric` 主要对多被试测试集（如 9/3/3）有用。
- 这个补丁不伤害结果，但对当前 LOSO 不是关键。

**不知道**

- Codex 是否原本期望用 `SubMetric` 做 LOSO 的某种被试级统计；
- 还是它只是通用代码路径。

**状态**

解释差异；低风险。

---

## Q10. 诊断报告提到的 22 个变体与 predictions 当前不存在

**Codex 原文（`docs/diagnosis_report.md`）**

> 结论基于已完成的 22 组实验…
>
> 给 LibEER 的 best checkpoint 加 trial 级重评（纯推理）…
>
> 用已保存的 predictions/features 补图。

**现状**

- 当前 `results/` 只有本轮生成的 DGCNN/RGNN 结果。
- `find` 没有找到 22 个变体的 `metrics.json` 或旧 `predictions.npy`。
- 旧 4 小时 LibEER 训练只保留最后一个 fold 的 checkpoint（后来我们已改为 per-fold 保存）。

**我的判断**

- Stage 1 的“汇总 22 个变体”“用旧 predictions 做统计”当前**无法执行**。
- 我不会编造这些产物；需要的数字只能在新协议下重新生成。

**不知道**

- 这些产物是否在别的机器/备份里；
- 如果存在，是否与当前代码版本一致。

**状态**

产物缺失；Stage 1 部分阻塞。

---

## Q11. 修 fix 1 后参数量从 0.265M 变为 0.394M

**Codex 原文（`docs/diagnosis_report.md` §3.3）**

> 一个约 0.27M 参数（若去掉 flat 分支约 0.13M）… 的归纳式模型。

**我们的实测**

- 修改前：0.265M。
- 修 fix 1 后：0.394M（增加了 `node_proj: 62*32 → 64`）。
- 仍然轻量，但不再是 0.27M。

**我的判断**

- 论文/文档里的参数量口径必须更新。
- “0.27M”不能再直接引用；应写实测值并说明是否包含 flat 分支。

**不知道**

- 最终模型是否保留 flat 分支；
- 最终参数量会随 R0–R3 配置变化。

**状态**

需要更新文档和论文口径。

---

## Q12. 早上 4 小时实验是旧协议，不是 Codex 协议

**事实**

- 2026-12-08 11:10–15:16 跑的 LibEER DGCNN 使用的是：
  - `seed_sub_independent_leave_one_out_setting`
  - session 1
  - window-level
  - `val=test`
- 结果：acc 0.6268 ± 0.1431，macro-F1 0.5891 ± 0.1726。
- 它是在用户明确要求“完全按照 Codex 方案”之前启动的，依据是项目旧文档 `TASKS.md` / `autodl_manual.md`。

**我的判断**

- 它不是 Codex `protocol_v2` 的主表结果；
- 只能作为 legacy 参考、管线冒烟、以及“旧协议乐观偏差”的对照；
- 不应与 strict 结果混表。

**不知道**

- 旧协议单项 `val=test` 的精确偏差（见 Q5）。

**状态**

已标记 legacy；不进入主表。

---

## 4. 当前无法回答的问题

1. `val=test`、13 vs 14 训练被试、1 个源验证被试各自对 15.5 点差距贡献多少？
2. 2 个源验证被试是否显著优于 1 个？
3. ~~ℓ2,1 on logits、熵最小化、top-k 三者哪个最适合 SEED LOSO？~~
   已部分回答（2026-12-08/09 两次对照）：ℓ2,1 在 logits 与概率上都推向均匀（行熵→1.0000），
   `entropy`/`topk_tail` 能降熵但会塌缩到 2–5 条边，硬 top-k 能把支撑集精确固定为 k。
   仍未回答：真实 LOSO 上哪个更好 → 见 `problems.md` P2/P3。
4. 先验图 `clamp(min=0)` 与 signed normalization 哪个更好？
5. Codex 的“SEED 全量确认”是否指全 3 session？
6. trial-level 主表是否接受 post-hoc logits 平均？
7. 22 个旧变体产物是否存在备份？

在得到实验证据前，以上都保持“未知”，不写成结论。
