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

## 2026-12-19-13:10 · 夜间补课队列跑完：R0–R4 补齐 5 seeds；Holm 校正后无显著正增益（R0 最高）；新增统计脚本

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-19-13:10`）
- **触发**：夜间队列 `queue_badgformer_codex_repair_multiseed.sh` 00:25 → 13:08 结束（deadline 13:00 触发，失败 0 个，最后 5 个任务按计划跳过）。

### 改动

| 文件 | 改动 |
|---|---|
| `scripts/analyze_codex_repair_results.py` | **新增**。汇总 codex_repair 全部结果；被试级配对 Wilcoxon + Holm（protocol_v2 统计口径：多种子先在被试内平均），输出 JSON |
| `docs/evidence/exp_20261219_badgformer_codex_repair_multiseed.md` | **新增**。夜间队列实验记录（入库） |
| `docs/evidence/codex_repair_multiseed_stats.json` | **新增**。统计原始输出（per-config 被试向量与全部对比） |
| `logs/exp_20261219_badgformer_codex_repair_multiseed.md` | 本地实验记录（gitignore） |
| `docs/results_summary.md` | 更新 codex_repair 结果表（5 seeds）、结论与"仍然缺的结果" |

### 结果（被试级 n=15；多种子先在被试内平均）

| 配置 | seeds | acc | macro-F1 |
|---|---|---|---|
| R0 无图 + 等权融合 | 5 | 0.5307 ± 0.1156 | 0.4397 ± 0.1529 |
| R1 + 逐频段动态图 | 5 | 0.5182 ± 0.0984 | 0.4200 ± 0.1201 |
| R2 + 硬 top-10 | 5 | 0.5067 ± 0.0943 | 0.4053 ± 0.1179 |
| R3 + 时序约束 λ=1e-3 | 5 | 0.5040 ± 0.0936 | 0.4017 ± 0.1165 |
| R4 + 频段门控 | 5 | 0.5209 ± 0.1040 | 0.4198 ± 0.1348 |
| 默认主配置（gate + 稠密图） | 3 | 0.5155 ± 0.0951 | 0.4116 ± 0.1195 |

预设对比（6 个，被试级配对 Wilcoxon + Holm）：**全部 Holm p = 1.0**；均值差方向多为负
（R1−R0 −0.0124 / R2−R1 −0.0116 / R3−R2 −0.0027 / R4−R3 +0.0169 / R2−R0 −0.0240 / R4−R0 −0.0098）。
单 seed 2024 上的 R2>R0（+0.031）在 5 seed 下反转为 −0.024（5/8/2）。

其它（单 seed 2024 除注明外）：λ=1 0.5378、λ=10 0.5200、λ=100 0.4978；
E30 0.4667 / E60 0.5022 / E100 0.5422；3-session 默认 3 seeds 0.5141/0.4258；
3-session R2/R3/R4 仅 1–2 seeds。

### 发现

1. **无显著正增益**：5 seeds 下所有预设对比 Holm 后不显著（全 1.0），且方向多为负；
   R0 无图基线均值最高 → 目前没有证据支持"逐频段动态图 / top-10 稀疏 / 时序约束 / 频段门控"。
2. **R3≈R2 仍是空测**：5 个 seed 中 4 个 predictions.npy md5 完全相同（仅 seed 2025 略差）；
   problems.md P2 未解决。
3. **epoch 预算（P12）**：E30 0.4667 < E60 0.5022 < E100 0.5422（单 seed 2024），
   提示 60 epoch 可能欠训练，需多 seed 确认。
4. **λ 扫描无反例**：λ=1 略高（0.5378）、λ=10/100 下降，未找到可用的"甜点"。

### 未验证 / 风险

- λ 扫描 / E30/E100 / 多数 3-session 单 seed；除 R0–R4 六对比外未做多重校正。
- 仅 SEED session 1（3-session 只覆盖部分配置）；无 SEED-IV / stimulus-holdout。
- P2/P4/P9/P12 仍未解决。

### 回滚

```bash
git revert <本轮提交哈希>   # 仅撤销新增脚本/文档；results/ 与本地产物不受影响
```

---

## 2026-12-19-00:30 · codex_repair 缓存 R0–R3 重训完成（seed 2024）；R2=R3 仍为空测；启动夜间多 seed 队列

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-19-00:30`）
- **触发**：R0–R3 codex_repair 队列 00:25:26 结束，需要汇总结果并登记夜间补课队列（充分利用 4090 至 2026-12-19 14:00 前）。

### 改动

| 文件 | 改动 |
|---|---|
| `code/experiments/queue_badgformer_codex_repair_multiseed.sh` | **新增**。夜间补课队列：R0–R3 seeds 2025/2026、R4 ×3 seeds、默认配置 2025/2026、λ∈{1,10,100} 扫描、epoch 预算 E30/E100、3-session（sessions=1,2,3）、额外 seeds 2027/2028；deadline 2026-12-19 13:00 后不再启动新任务 |
| `docs/evidence/exp_20261218_badgformer_codex_repair_R0_R3.md` | **新增**。R0–R3 修复缓存重训记录（入库） |
| `logs/exp_20261218_badgformer_codex_repair_R0_R3.md` | 本地实验记录（`logs/` 被 gitignore） |
| `docs/results_summary.md` | 顶部新增 codex_repair 结果表；旧 185 窗截断版结果标注"已作废，仅留档" |

### 结果（15 折，seed 2024，padded 缓存）

| 配置 | acc | macro-F1 | 训练耗时 | 参数 |
|---|---|---|---|---|
| R0 无图 + 等权融合 | 0.5022 ± 0.1509 | 0.4042 ± 0.1895 | 12.99 min | 389,072 |
| R1 + 逐频段动态图 | 0.5155 ± 0.1391 | 0.4152 ± 0.1748 | 15.92 min | 394,340 |
| R2 + 硬 top-10 | 0.5333 ± 0.1380 | 0.4406 ± 0.1816 | 16.17 min | 394,340 |
| R3 + 时序约束 λ=1e-3 | 0.5333 ± 0.1380 | 0.4406 ± 0.1816 | 16.58 min | 394,340 |

逐被试配对差：R1−R0 = +0.0133（5/6/4），R2−R1 = +0.0178（5/4/6），
R2−R0 = +0.0311（6/5/4），R3−R2 = 0（0/0/15）。

### 发现

1. **R3 与 R2 的 `predictions.npy` md5 完全相同**（`9983edfb…`），`adjacency.npy` 不同
   （`fc36e4ef…` vs `8be5dc6a…`）→ λ=1e-3 仍小于可测阈值，**这一档仍是空测**
   （problems.md P2 在 codex_repair 中未修，只加了 mask）。
2. 数值相对旧截断版全部上升（R0 0.4844→0.5022；R1 0.4533→0.5155；R2 0.5022→0.5333），
   但缓存变了，**不能归因于修复或模型**；单 seed。
3. R0 参数 389,072（无图分支不再实例化图模块，P8 修复后口径正确）；R1–R3 394,340。

### 未验证 / 风险

- 单 seed；配对差未做 Wilcoxon + Holm 校正。
- `queue_badgformer_codex_repair_multiseed.sh` 运行中（00:25:46 起）；若某任务失败只记录日志并继续，deadline 13:00 后不再启动新任务。
- 内层验证 15 trials/折，best epoch 1–55 波动大（P4）；无特征归一化（P9）。
- 旧 185 窗截断版结果仍在 `results/` 本地目录中（未删除），仅作留档，不再引用。

### 回滚

```bash
git revert <本轮提交哈希>   # 仅撤销文档/脚本；results/ 与本地产物不受影响
```

---

## 2026-12-18-23:24 · codex_repair 修复缓存首次正式重训（主配置）；新增 R0–R3 自动重训队列

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-18-23:24`）
- **触发**：按 `docs/codex_repair.md` 在 AutoDL（RTX 4090）上执行：修复版 smoke test → `--force-cache` 重建完整窗口缓存 → 去掉 `--debug` 的正式训练；同时登记修复缓存下的 R0–R3 重训队列（旧结果基于 185 窗截断缓存，全部作废）。

### 改动

| 文件 | 改动 |
|---|---|
| `code/experiments/queue_badgformer_codex_repair_R0_R3.sh` | **新增**。等待主训练 PID 退出后，自动按旧登记配置重训 R0–R3（60 epoch / batch 16 / seed 2024 / `--val-subjects 1` / `--band-fusion mean`），产物写到 `results/SEED_LOSO/BADGFormer-R{0,1,2,3}-codex_repair_seed2024/` |
| `docs/evidence/exp_20261218_badgformer_codex_repair_main.md` | **新增**。本轮正式训练实验记录（入库） |
| `logs/exp_20261218_badgformer_codex_repair_main.md` | 本地实验记录（`logs/` 被 gitignore，不入库） |
| — | 未改模型代码；使用 `codex_repair` @ `363ba51` |

### 运行结果

- 修复版 smoke test：`MODEL_REPAIR_SMOKE_OK device=cuda`
- 缓存重建：`/root/autodl-tmp/SEED/cache/seed_de_1s_padded.npz`，`X=(675, 265, 62, 5)`，`lengths` 185..265（旧 185 截断版保留 81.8% 窗口）
- 正式训练（15 折 source-only LOSO，session 1，225 trials）：**acc 0.5022 ± 0.1231，macro-F1 0.4015 ± 0.1511**，参数 394,340（0.39M），15.78 分钟
- 产物：`results/SEED_LOSO/BADGFormer-codex_repair_seed2024/`（`metrics.json` / `predictions.npy` / `labels.npy` / `features.npy` / `band_gates.npy` / `adjacency.npy`）
- 可复现命令见 `docs/evidence/exp_20261218_badgformer_codex_repair_main.md`

### 未验证 / 风险

- 单 seed（2024）、无被试级配对检验；不能与旧（185 窗截断）结果直接比较。
- 本次是 `train_loso.py` 默认主配置（`--band-fusion gate`、`--graph-topk 0` 稠密图、无辅助损失），不是 R0–R3 消融中的任何一档。
- `problems.md` 的核心问题（P2/P4/P6/P9/P12）仍未解决。
- R0–R3 重训队列已启动（23:23:30 开始 R0），截至提交时尚未跑完；其记录将在跑完后另提交。

### 回滚

回滚本次提交即可（仅新增脚本与记录文档，未改既有代码/结果）。

---

## 2026-12-9-22:05 · 数据审计脚本 + 线性基线脚本；撤回"线性探针碾压深度模型"的错误结论

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-22:05`）
- **触发**：外部评审（Codex）对上一轮的三条质疑：
  ① 缓存是否真的含三个 session；② 线性基线的数字是否有成功日志、C 是否用测试集选；
  ③ SEED-IV 的检索范围不足。逐条复核后，**两条成立、一条不成立**。

### 改动

| 文件 | 改动 |
|---|---|
| `scripts/dataset_audit.py` | **新增**。输出 `docs/evidence/dataset_manifest.json`：缓存 md5、trial 数、session/被试/标签分布、shape、NaN/Inf、逐 trial 原始窗口数与截断比例 |
| `scripts/linear_probe_baseline.py` | **新增**。trial 平均 DE + LOSO + **源被试内部留 2 个选 C**；支持 `--scaler {std,none}`；输出逐被试 JSON |
| `problems.md` | 新增 §6「线性基线复核」，撤回并更正原结论 |
| `docs/evidence/` | 新增 manifest、审计日志、线性基线日志与三份 JSON |

### 复核结果

**① 缓存确实包含三个 session（质疑不成立）**

```text
fields: X, y, subject, files
N=675, 唯一文件 45 个, session 分布 {1:225, 2:225, 3:225}
标签分布 {0:225, 1:225, 2:225}, X=(675,185,62,5) float32, NaN=False, Inf=False
```

**② 原线性基线数字有泄漏（质疑成立，结论已撤回）**

原 3-session 的 `0.5748` 是**固定 C=0.01 并直接看测试结果**得到的。改为内层选 C 后：

| 分类器 | session 1 | 三 session |
|---|---|---|
| Majority | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 |
| LogisticRegression | 0.5200 ± 0.1407 | 0.5037 ± 0.1132 |
| LinearSVM | 0.5111 ± 0.1325 | 0.5378 ± 0.1423 |

与 R2（0.5022 / 0.4089）逐被试比较（session 1）：
LogReg − R2 = **+0.0178**（8 胜 7 负，Wilcoxon p=0.460）；
LinearSVM − R2 = **+0.0089**（9/5/1，p=0.637）。

**更正**：原话"深度模型没有一个跑赢线性探针"**不成立**，改为
"线性探针与 R2 在统计上无法区分"。但"只看试次平均的线性模型就达到同等水平"
这一事实仍然成立，sanity floor 的要求不变。

**③ SEED-IV 检索范围不足（质疑成立，已扩大）**

重新检索：`/root`（含 `/root/datas`，为空）、`/autodl-pub`（AutoDL 公共数据集挂载，
仅含视觉/语音数据集）、`/mnt`（空）、`/home`（空）；`/data` 不存在；
`-iname "*seed*"` 与 `*SEED*IV*` 均无匹配；`*seed*.zip|tar*|rar` 无匹配。
**结论修正为**："在已检查的范围内（`/root`、`/autodl-pub`、`/mnt`、`/home`，
深度 ≤6，大小写不敏感）未发现 SEED-IV；不排除其他挂载点或未上传。"

### 未验证 / 风险

- 线性探针用**试次时间平均**特征，与深度模型的逐窗序列输入不同，只能作为 sanity floor，
  不能写成"同协议对比"。
- 三个 session 是嵌套在被试内的重复测量，**不能当 45 个独立样本**；本轮所有统计仍按
  n=15 被试计算。
- σ 归一化对照只做了 session 1（std 0.5200 vs raw 0.5289，差 0.9 点），
  在配对差 sd≈0.14、n=15 下属于噪声，**不足以支持任何方向性结论**。
- 原报告"5 个 seed 也不可能显著"表述过强，已按评审意见改为
  "在当前被试间异质性下，增加 seed 无法保证检测到 1–5 点的小效应"。

### 回滚

```bash
git revert <本轮提交哈希>
```

---

## 2026-12-9-12:15 · 时序约束强度扫描跑完；新增 problems.md 交付外部方案（无代码改动）

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-12:15`）
- **触发**：λ=1e-3 的 R3 是空测（见 2026-12-9-11:32 条），需要补强度扫描；
  同时用户要求把待决策问题集中成文档交给外部方案（Codex）处理。

### 改动

| 文件 | 改动 |
|---|---|
| `problems.md` | **新增**。P1–P12 共 12 个待决策问题，每条含：类型、现象、证据（代码位置/数值/产物路径）、已做处理、候选方案、需要 Codex 回答的具体问题；另含"已确认事实"与"不要做的事"两节 |
| `docs/evidence/seed_trial_lengths.json` | **新增**。675 个 trial 的长度统计（`whosmat` 只读头） |
| `docs/results_summary.md` | 重写。原文写"没有运行真实 EEG 训练"，已过时；换成本轮真实结果表与限制说明 |
| `logs/exp_20261209_r3_lambda_sweep.md` | **新增**（本地产物）。强度扫描实验记录 |
| `questions.md` | 更新：Q3 标记为"部分已回答"并指向 `problems.md`；顶部加说明区分两份文档 |

### 强度扫描结果（15 折，seed 2024，其余配置与 R2 相同）

| λ | acc | macro-F1 | 归一化行熵 | top-10 质量 | 相对 R2 逐被试 acc |
|---|---|---|---|---|---|
| 0（=R2） | 0.5022 ± 0.1231 | 0.4089 ± 0.1753 | 0.8238 | 0.571 | — |
| 1 | 0.5067 ± 0.1255 | 0.4105 ± 0.1702 | 0.8469 | 0.542 | +0.0044，4/2/9 |
| 10 | 0.4578 ± 0.1095 | 0.3552 ± 0.1605 | 0.8376 | 0.580 | −0.0444，0/5/10 |
| 100 | 0.4711 ± 0.1272 | 0.3692 ± 0.1736 | 0.7410 | 0.693 | −0.0311，4/5/6 |

- 趋势：λ 增大 → 图更尖（行熵 0.824→0.741）→ acc 不升反降。
  **没有任何一档超过 λ=0**，λ=10/100 都低于 R2。

### 关键证据（P1：数据截断不是"轻微"的）

用 `scipy.io.whosmat` 扫全部 675 个 trial（只读文件头，不加载数据）：

```text
采样点数 min/median/max = 37001 / 47001 / 53001  → 窗口数 185 / 235 / 265
截断到 t_min=185 后：窗口总量只剩 81.8%，只有 6.7% 的 trial 未被截断
中位 trial 丢 21.3%，最长 trial 丢 30.2%
```

原件：`docs/evidence/seed_trial_lengths.json`。

### 未验证 / 风险

- 扫描全部是**单 seed**；λ=10/100 的掉点是否超出被试噪声，**不知道**。
- 时序惩罚的量纲问题本身没修（仍对 $C^2=3844$ 个元素平均），
  换度量后结论可能不同，这一点已写入 `problems.md` P2 的候选方案。
- `problems.md` 里 P5 的归因（15 点差距）只是列出候选因素，**没有做分解实验**，
  任何"因为 val=test 所以掉 15 点"的说法目前都没有证据。
- 按用户要求，**本轮之后实验全部停机**，等外部方案对 P1/P2/P5 给出处置意见再继续。

### 回滚

```bash
git revert <本轮提交哈希>
```

---

## 2026-12-9-11:32 · R0–R3 消融跑完（无代码改动）；发现 R3 的 λ 过小，等于没测

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-11:32`）
- **触发**：R0–R3 队列 11:24:53 结束，需要汇总并核实每一档是否真的改变了机制。

### 改动

| 文件 | 改动 |
|---|---|
| `logs/exp_20261209_badgformer_R0_R3.md` | 新增实验记录（本地产物，`logs/` 被 gitignore） |
| — | **本轮没有改代码**；只记录结果与一个新发现的实验设计缺陷 |

### 结果（15 折，seed 2024，内部验证选 epoch）

| 配置 | acc | macro-F1 |
|---|---|---|
| R0 无图 + 等权融合 | 0.4844 ± 0.1344 | 0.3874 ± 0.1830 |
| R1 + 逐频段动态图 | 0.4533 ± 0.1045 | 0.3571 ± 0.1286 |
| R2 + 硬 top-10 | 0.5022 ± 0.1231 | 0.4089 ± 0.1753 |
| R3 + 图时序约束 λ=1e-3 | 0.5022 ± 0.1231 | 0.4089 ± 0.1753 |

逐被试配对差：R1−R0 = −0.031（5/5/5），R2−R1 = +0.049（6/5/4），
R2−R0 = +0.018（4/4/7），R3−R2 = 0（0/0/15）。

### 发现的问题（依据）

1. **R3 与 R2 的 `predictions.npy` md5 完全相同**（`5298e114…`），
   `adjacency.npy` md5 不同（`f156268c…` vs `27d413f6…`），
   折 1 第 60 epoch 训练 loss 仅差第 4 位小数（0.3059 vs 0.3056）。
2. 原因：`graph_temporal_smoothness` 实测 ≈ 2.7e-3，乘 λ=1e-3 → **2.7e-6**，
   而 CE 在 0.3–1.0 量级。该惩罚小到无法产生可测影响。
3. 因此 **"R3 相对 R2 无变化"不能解读为"时序约束无效"**，只能说明这一档配置失效。
   这是实验设计缺陷，不是模型结论。

### 未验证 / 风险

- R1 低于 R0、R2 高于 R1 的"U 形"是否真实：单 seed、n=15、未做配对检验与 Holm 校正，
  **不下结论**。
- 时序约束在合理强度下是否有效：**不知道**，正在跑 λ ∈ {1,10,100} 的强度扫描
  （`results/SEED_LOSO/BADGFormer-R3-L{1,10,100}_seed2024/`）。
- `adjacency.npy` 是"每折首个测试 batch 的均值图"再跨折平均，是平均图；
  用它的行熵/top-10 质量只能看方向，**不能用来数每条边是否为 k**。

### 回滚

仅新增本地日志，无代码改动，无需回滚。

---

## 2026-12-9-10:44 · 修 shell 脚本 CRLF 行尾（R0 训练成功却被判失败的根因）

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-10:44`）
- **触发**：R0 训练已完成 15 折并写出 `metrics.json`，但队列记录 `R0 失败，rc=127`，队列因此中断，R1–R3 没跑。

### 改动

| 文件 | 改动 |
|---|---|
| `code/experiments/*.sh`、`scripts/*.sh`（共 27 个 shell 脚本） | 行尾由 CRLF 改为 LF（`sed -i 's/\r$//'`） |
| `.gitattributes` | 新增：`*.sh/*.py/*.md/*.json/*.yml` 强制 `eol=lf`，防止再被 Windows 端提交回 CRLF |
| `code/experiments/queue_badgformer_R0_R3.sh` | 增加保护：若退出码非 0 但 `metrics.json` 已生成，只告警并继续，判定为完成 |

### 原因（依据）

- 真实报错（`logs/badgformer/R0_seed2024.log` 最后一行）：
  ```text
  code/experiments/run_badgformer_seed.sh: line 53: $'\r': command not found
  ```
  脚本尾部多余的 `\r` 被 bash 当成命令名，返回 127；Python 训练本身已正常结束
  （日志中有 `===== 完成 =====`、`用时 9.98 分钟`、`产物: ...`）。
- 仓库最初在 Windows 上编写，`file` 检测出 27 个 `.sh` 为 CRLF。Python 能容忍 CRLF，
  bash 不能，所以此前只在"脚本最后一行"才暴露。

### 证据（R0 已完成，结果有效）

```text
mean acc 0.4844 ± 0.1344
mean f1  0.3874 ± 0.1830
用时 9.98 分钟，15 折，seed 2024，内部验证最优 epoch 分布 6–57
产物 results/SEED_LOSO/BADGFormer-R0_seed2024/{metrics.json,predictions.npy,...}
```

重启队列后：`跳过 R0（已有 metrics.json）` → `开始 R1`。

### 未验证 / 风险

- **只转换了 `.sh`，Python 与 Markdown 仍是 CRLF**：它们能正常运行，转换会产生上千行无意义的 diff，故本轮不动；`.gitattributes` 会在下次提交时逐步规范化。
- R0 的 `best_epoch` 跨度 6–57（见 `metrics.json` 的 `per_subject`），说明验证集只有 45 个 trial 时选出的 epoch 很不稳定，这是内层验证方案的固有噪声，**未验证**是否该改用固定 epoch 或多次内部划分。
- R0 是"无图"配置，图模块参数（5268 个）不参与前向，有效参数 0.389M，论文中不能写成与 R1 参数量相同。
- 本轮只跑了 seed 2024，尚不能做任何显著性判断。

### 回滚

```bash
git revert <本轮提交哈希>   # 注意：会把这 27 个脚本改回 CRLF，队列会再次 rc=127
```

---

## 2026-12-9-10:43 · 修 R0–R3 队列的日志命名 bug；补 GitHub 推送代理说明

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-10:43`）
- **触发**：启动 `queue_badgformer_R0_R3.sh` 后发现日志文件名是 `RR0_seed2024.log`、目录打印成 `BADGFormer-RR0` 的样子（`run_stage "R0"` 与外层 `R${name}` 重复加前缀）；同时上一轮提交推送时 GitHub 直连失败。

### 改动

| 文件 | 改动 |
|---|---|
| `code/experiments/queue_badgformer_R0_R3.sh` | 去掉重复的 `R` 前缀：日志改为 `$LOG_DIR/${name}_seed${SEED}.log`，输出改为 `开始 ${name}` / `完成 ${name}`（`name` 本身已是 `R0`…`R3`）；`VAL_SUBJECTS` 变量保留供后续使用 |
| `docs/autodl_manual.md` §8 | 新增一行排错：`git push` 出现 `HTTP2 framing layer` / `GnuTLS recv error (-110)` / 443 超时时，先 `source /etc/network_turbo` 走代理，再 `git -c http.version=HTTP/1.1 push` |

### 原因（依据）

- 第一次启动的实际输出为 `[2026-12-09 10:31:20] 开始 RR0`，且 `logs/badgformer/` 下生成的是 `RR0_seed2024.log`（已随 `pkill` 与 `rm -rf results/SEED_LOSO/BADGFormer-R0_seed2024` 清理）。
- 结果目录 `BADGFormer-${name}_seed${SEED}` 用的是 `${name}`，所以目录名是对的（`BADGFormer-R0_seed2024`），**只有日志与打印错**；不影响实验数值，但会让溯源找不到日志。
- 推送失败的真实报错：`curl 16 Error in the HTTP2 framing layer` → 换 HTTP/1.1 后 `Failed to connect to github.com port 443 after 129738 ms`；`/etc/network_turbo` 提供的代理测通（`github=200 time=2.4s`），随后 `git push` 成功（`f4faa0a..3892651`，tag `archive-2026-12-9-1026` 同步）。

### 证据

```text
$ tail -1 logs/badgformer/queue_R0_R3.log
[2026-12-09 10:32:01] 开始 R0            # 修复后重启

$ git ls-remote origin refs/heads/main
38926510da5bdda3ec73d7110f4a99828158a847    # 与本地 HEAD 一致
```

### 未验证 / 风险

- 队列在 10:32 重启后**正在跑 R0**，重启时 R0 已完成 13/15 折的那次运行被 `pkill` 终止，其半成品目录已删除，因此 R0 是**从头重跑**，没有混入两次运行的折。
- 代理地址 `172.26.1.26:12798` 来自 `/etc/network_turbo`，AutoDL 可能变更；若失效需重新查看该文件，**不要硬编码**。
- 该代理是学术加速，官方声明不保证稳定性；推送失败时先重试，不要立刻怀疑凭据。

### 回滚

```bash
git revert <本轮提交哈希>
```

---

## 2026-12-9-10:26 · 补内层验证选 epoch、真实 SEED 稀疏对照、R0–R3 队列脚本

- **提交**：本轮提交（见 `git log`，标题即 `2026-12-9-10:26`）
- **触发**：
  1. `docs/protocol_v2.md` 要求"验证集只从当前折的源被试中固定划分"，但 `train_loso.py` 之前**没有验证集**，只按固定 epoch 训练，属于协议偏离；
  2. 上一条记录只做了合成数据对照，真实 SEED 对照未跑（DE 缓存当时还在构建）；
  3. R0–R3 单因素消融需要一个可重入的队列脚本。

### 改动

| 文件 | 改动 |
|---|---|
| `code/src/training/train_loso.py` | 新增 `--val-subjects`（默认 1）与 `--select-metric`（默认 macro_f1）；每折从**源被试**中确定性轮换留出 1 个做内层验证，按验证指标保存最优 epoch，训练结束后载入该权重再评测试集；`per_subject` 增加 `val_subjects`/`best_epoch`/`val_f1_at_best` |
| `code/experiments/queue_badgformer_R0_R3.sh` | 新增 R0–R3 单因素队列（R0 无图+等权融合 → R1 加逐频段图 → R2 加硬 top-k → R3 加图时序约束），带 flock、已有 `metrics.json` 自动跳过 |
| `scripts/compare_graph_sparsity.py` | `--cache` 默认值从目录改为 `…/SEED/cache/seed_de_1s.npz` |
| `docs/evidence/graph_sparsity_seed_20261209_1026.json` | 真实 SEED 上的稀疏对照原始结果 |

### 原因（依据）

- `protocol_v2.md`：「验证集只从当前折的源被试中固定划分」「不能使用测试集选择 epoch」。原来固定 60 epoch 训练、没有验证集，虽然不会泄漏测试集，但**没有遵循协议要求的选模型流程**，R0–R3 若沿用会与协议不一致，需要返工。
- 内层验证只从 `base.subject != test_subj` 的样本里划，测试被试在 `np.where` 阶段就被排除，代码路径可查（`train_loso.py` 折循环内 `train_all` / `val_idx` / `train_idx`）。
- 真实 SEED 对照复现命令：
  ```bash
  OMP_NUM_THREADS=4 PYTHONPATH=code python scripts/compare_graph_sparsity.py \
      --source seed --subjects 1,2,3,4 --sessions 1 --steps 240
  ```
  缓存：`/root/autodl-tmp/SEED/cache/seed_de_1s.npz`（675×185×62×5）。

### 证据（真实 SEED，240 step，seed 2024，被试 1–3 训练 / 4 测试）

```text
none        λ=0    H_norm=0.9937  supp=30.93  top10=0.2068  maxp=0.0243  scale=2.66
hard_topk10 λ=0    H_norm=0.5576  supp=10.00  top10=1.0000  maxp=0.1090  scale=2.59
l21_logits  λ=0.1  H_norm=1.0000  supp=29.65  top10=0.1647  maxp=0.0169  scale=2.69
l21_logits  λ=0.5  H_norm=1.0000  supp=29.62  top10=0.1638  maxp=0.0167  scale=2.68
l21_probs   λ=0.1  H_norm=0.9989  supp=31.75  top10=0.1817  maxp=0.0195  scale=2.60
entropy     λ=0.1  H_norm=0.1808  supp= 3.39  top10=0.9792  maxp=0.7696  scale=3.18
topk_tail   λ=0.1  H_norm=0.7067  supp=12.59  top10=0.6961  maxp=0.2439  scale=2.93
topk_tail   λ=0.5  H_norm=0.2872  supp= 4.97  top10=0.9774  maxp=0.6177  scale=3.10
```

- 与合成实验一致：`l21_logits` 的 H_norm 仍是 **1.0000**（完全均匀）、top-10 质量为 0.165 < 基线 0.207，方向与稀疏相反；λ=0.1 与 0.5 指标几乎相同（scale 2.69 vs 2.68），说明惩罚被 `logit_scale` 抵消。
- **R2 采用硬 top-k**：只有它把支撑集精确固定为 k（实测 10.00），且不引入额外损失权重，符合单因素原则。

### 未验证 / 风险（必须坦白）

- **真实对照的准确率不可用**：只有 45 个测试 trial、240 步、1 个 seed，`none`=0.267、`hard_topk`=0.400、其余 0.267–0.333，差异约等于 3–6 个样本，是噪声。**只采用其中的稀疏度指标**，不据此宣称精度提升。
- 内层验证的被试轮换规则（`src_subjects[(fold-1) % n]`）是**任意但有确定性的约定**，没有比较过其它划分方式；验证集只有 45 个 trial，选出的 `best_epoch` 方差可能很大。
- `--val-subjects` 会减少每折训练被试数（13→12），因此**新的 BADG-Former 结果不能与任何"13 训练被试"的旧结果直接比较**；本仓库此前没有 BADG-Former 正式结果，暂无冲突。
- R0 的图模块参数（5268 个）不参与前向，总数仍显示 0.394M，但**有效参数只有 0.389M**；论文表格里不能写"R0 与 R1 参数量完全相同"。
- DE 缓存实测 `T=185`（`X=(675,185,62,5)`），而 `seed_dataset.py` 文档写的是 235。原因是 SEED 各 trial 采样点数不同（同一文件里就有 47001/46601/41201），`build_cache` 统一截断到最短的 `t_min`，**等于丢掉了长 trial 的尾部**。未修，列入 Stage 4 数据管线任务。
- R0–R3 队列脚本本轮只做了 `bash -n` 语法检查和合成张量前向验证，**尚未真实启动**。

### 回滚

```bash
git revert <本轮提交哈希>
```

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

- 真实 SEED 上的稀疏对照已完成（见 2026-12-9-10:26 条），合成数据对照见 2026-12-8-22:10 条。
- `Stage 3 R0–R3` 单因素消融：脚本已就绪，**尚未启动**。
- fix 3 的"是否塌缩成 hub 会伤性能"：**不知道**，需 R2 实验区分。
- DE 缓存 `T=185` 的截断问题：未修，列入 Stage 4 数据管线任务。
