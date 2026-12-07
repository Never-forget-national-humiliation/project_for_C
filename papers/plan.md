# BADG-Former：频段自适应动态图 Transformer 的 EEG 情绪识别

> C 会（CCF-C / 三区）投稿方案 · 目标：2027 年 7 月前录用
> 制定日期：2026-10-25 | 调研范围：2023–2026 年 JCR 一区（TAFFC / TNNLS / JBHI / Information Fusion / KBS / ESWA）与 CCF-C 会议论文

---

## 0. 背景与硬约束

| 项目 | 内容 |
|---|---|
| 目标 | 基于 **Transformer + 图** 的 EEG 情绪识别论文，确保中 C 会（CCF-C） |
| 硬截止 | **2027 年 7 月前录用**（反推只有两个可投窗口，见 §6） |
| 现状 | 从零开始：无代码、无预处理管线、数据待申请 |
| 可用数据 | SEED / SEED-IV / DEAP（均已就位，本地 datas/） |
| 创新侧重 | 跨被试 / 域泛化 + 动态图学习 + 轻量高效 |
| 计算资源 | 待确认（方案已按单卡消费级 GPU 设计） |

---

## 1. 一区顶刊在做什么（调研结论）

### 1.1 顶刊的"完整配方"

```
DE 五频段特征  →  图 / 卷积建模空间  →  Transformer 建模时间  →  一个泛化卖点
                                                                  （域自适应 / 域泛化 /
                                                                    数据增强 / 可解释性）
```

"Transformer + 图"正是当前最热组合：ACC 的 BGAGCN-MT（TAFFC 2024）、EmT（TNNLS 2025）都是这一架构。**方向本身成立，不需要换。**

### 1.2 关键对标数字

| 数据集 / 协议 | 文献区间 | SOTA |
|---|---|---|
| SEED 跨被试 LOSO | 55% – 93%（波动极大） | 92.7%（BF-GCN）– 93.6%（TAFFC 条件对抗） |
| SEED-IV 跨被试 LOSO | — | ≈82% |
| SEED 主体依赖 | — | 97% – 98% |
| SEED-IV 主体依赖 | 92% – 99% | — |
| DEAP（V/A 二分类） | 普遍偏低 | ≈62% – 66% |

### 1.3 可利用的"方法学 gap"

- **EEGain**（arXiv:2505.18175）复现 216 篇论文，证明协议混乱、大量基线数字不可复现（TSception 差 2–3%）。
- **Sensors 2026, 26(17):5327** 证明试次混合划分导致被试身份泄漏：DEAP 上同特征识别被试身份 AUC 0.998，而被试独立评估跌至机会水平。

→ **"严格协议本身即贡献"是现成的引言卖点**：双报 LOSO 与 subject-dependent、全部基线自复现、报告被试级统计检验。

### 1.4 C 会录用线（实测 CCF-C 论文）

> **一个明确的小创新 + 2 个公开数据集 + 完整对比 / 消融 / 可视化 + 协议写清楚**

注意：IJCNN 2025 起对"纯模块拼接"明显收紧，贡献必须可被消融实验单独验证。

---

## 2. 论文方案：BADG-Former

### 2.1 核心主张（一句话）

> **逐频段异构图 + 拓扑变化速率正则，使动态图在 LOSO 跨被试下更稳定、更稀疏，且可与情绪脑区对照；配合无对抗的类原型对齐与频段共享 Transformer，以 ≈60% 的参数量达到与 EmT / FreqDGT 持平的泛化性能。**

**定位策略**：不追求超过 SOTA，而是——

| 维度 | 主张 | 支撑实验 |
|---|---|---|
| 性能 | 与 EmT / FreqDGT **持平** | LOSO 主表 + 被试级配对检验 |
| 稳定性 | 折间 **std 更小** | 每被试箱线图 + 多种子 |
| 效率 | 参数量 **约 60%** | 参数量 / FLOPS / 训练时长表 |
| 可解释 | 图结构 **可对照脑区** | 3 个定量指标 + 脑区热力图 |

这是 38–40% 录取率下唯一站得住的叙事。

### 2.2 架构（主配置已拍板，可直接实现）

```
原始 EEG
  │  ① 预处理：带通滤波 → 降采样 → 1s 滑窗 → STFT → 5 频段 DE → 按试次 z-score
  ▼
X ∈ R^{C×F×T}     C=62 (SEED/SEED-IV)，F=5 (δ θ α β γ)，T=滑窗数
  │
  │  ② 逐频段三合一邻接（每个频段 f 独立）
  │     A_f = α₁·A_pri + α₂·A_FC + α₃·A_learn
  │       A_pri  : 电极 3D 坐标高斯核静态先验
  │       A_FC   : 功能连接（试次内跨窗口 PLV 或 shrinkage PCC，top-k 稀疏）
  │       A_learn: 可学习节点嵌入 E_f∈R^{C×d} → softmax 邻接
  │       α      : 可学习融合系数（初值 1/3）
  ▼
  │  ③ 图正则（可消融）
  │     ℓ₂,₁ 稀疏正则 ‖A_learn‖₂,₁
  │     + 变化速率正则 Σ_t ‖A_f(t) − A_f(t−1)‖_F
  ▼
  │  ④ 空间编码：每频段独立 2 层 GCN/GAT（浅层防过平滑）
  │              时间窗间共享权重  →  H_f ∈ R^{C×d_h}
  ▼
  │  ⑤ 时间编码：五个频段【共享同一个】EEG Conformer 式 Transformer
  │              （1D 卷积降采样 + 位置编码 + 多头自注意力）
  │              ← 轻量卖点来源（参数量≈单模型）
  ▼
  │  ⑥ 频带融合：跨频段注意力门控加权 → 线性分类头
  ▼
  │  ⑦ 跨被试泛化（无对抗）：SupCon 损失 + EMA 类原型 MMD/余弦对齐（照 MAT）
  ▼
  分类输出
```

**辅助输出（可解释性，定量化）**：学习邻接稀疏度、相邻窗图相似度、学习边与情绪脑区重叠率 + 脑区对照热力图。

### 2.3 与最接近工作的差异（方法节放组件对照表，防 FreqDGT 撞车）

| 组件 | FreqDGT | BGAGCN-MT | BSGNet / MSFR-GCN | **本方法** |
|---|:---:|:---:|:---:|:---:|
| 逐频段独立建图 | ✗（频段加权） | ✗ | 部分 | **✓** |
| 跨频段门控融合 | ✗ | ✗ | 加权 | **✓** |
| 稀疏正则 + 拓扑变化速率正则 | ✗ | ✗ | ✗ | **✓** |
| 对抗 / 解耦 | ✓ | ✗ | ✗ | ✗（+ 对抗变体对照实验） |
| 类原型对齐 + SupCon | ✗ | ✗ | ✗ | **✓** |
| 频段共享 Transformer | ✗ | ✗ | ✗ | **✓** |

> 引言 gap 直接引用此表，把"与 FreqDGT 不同"变成**可验证陈述**而非修辞。

---

## 3. 必读论文清单（15 篇，全部经 DOI / 卷期交叉核验）

### 精读（3 篇）

| # | 论文 | 出处 | 为什么读 |
|---|---|---|---|
| 1 | **EmT: A Novel Transformer for Generalized Cross-Subject EEG Emotion Recognition** | IEEE TNNLS 2025, 36(6):10381-10393, DOI 10.1109/TNNLS.2025.3552603 · 代码 `github.com/yi-ding-cs/EmT` | 图+Transformer 跨被试 SOTA，架构同族，**必须复现对比** |
| 2 | **BGAGCN-MT: Bridge Graph Attention Based GCN With Multi-Scale Transformer** | IEEE TAFFC 2024, 15(4):2042-2054, DOI 10.1109/TAFFC.2024.3394873 | 顶刊"图+Transformer"模板；实验表格与写作结构对照；桥式注意力缓解过平滑的教训 |
| 3 | **FreqDGT: Frequency-Adaptive Dynamic Graph Networks with Transformer** | arXiv:2506.22807 / IEEE MIND 2025, pp.21-26 · 代码 `github.com/NZWANG/FreqDGT` | **本方案的起跑线**（最接近的已发表工作），必须逐条差异化 |

### 泛读（12 篇）

| # | 论文 | 出处 | 为什么读 |
|---|---|---|---|
| 4 | HN-DGTS: Hybrid Network Using Dynamic Graph Convolution and Temporal Self-Attention | IEEE TNNLS 2024, 35(12):18565-18575 | 动态图卷积 + 时间自注意力范式；动态 PCC 邻接更新方式可借鉴 |
| 5 | EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization | IEEE TNSRE 2023, 31:74-85 | 时间 Transformer 编码模板 + **必比基线** |
| 6 | BF-GCN: An Efficient Graph Learning System Inspired by Cognitive Prior Graph | IEEE TNNLS 2025, 36(4):7130-7144 | 先验图 + 数据驱动图融合范式来源；跨被试 92.72% / 82.03% 是对标数字 |
| 7 | GDDN: Graph Domain Disentanglement Network | IEEE TAFFC 2024, 15(3):1739-1753 | 图级域解耦范式，related work 必引；回应对抗 DA 的审稿问题 |
| 8 | MAT: Learning Domain- and Class-Disentangled Prototypes | IEEE TAFFC 2025 early access, arXiv:2509.01135 · 代码 `github.com/WuCB-BCI/MAT` | **原型对齐模块的直接来源**，也是基线表候选；无对抗、训练稳定 |
| 9 | AMDET: Attention Based Multiple Dimensions EEG Transformer | IEEE TAFFC 2024, 15(3):1067-1077 | 少通道轻量 Transformer 范例（8 通道 >90%） |
| 10 | ST-SHAP: hierarchical and explainable attention network | J. Neuroscience Methods 2025, Vol.414:110317 | 可解释性分析章节写法参照（本方案砍 SHAP，但保留其"注意力+脑区对照"结构） |
| 11 | EEGain: Evaluation in EEG Emotion Recognition — Review and Unified Framework | arXiv:2505.18175 · 代码 `github.com/EmotionLab/EEGain` | **协议不一致 / 数字不可复现的论证核心**，引言 gap 主引用 |
| 12 | LibEER: A Comprehensive Benchmark and Algorithm Library | IEEE TAFFC 2025, 16(4):3596-3613 · 代码 `github.com/XJTU-EEG/LibEER` | SEED 系列协议事实标准（**前 9 试次训练 / 后 6 试次测试**）+ 基线库 |
| 13 | Subject Identity Confounds qEEG Emotion Recognition on DEAP and DREAMER | Sensors 2026, 26(17):5327 | 身份泄漏证据（AUC 0.998），**LOSO 必报的理由** |
| 14 | Transformers in EEG Analysis: A Review | Sensors 2025, 25(5):1293 | 入门综述，术语对齐，related work 第一遍引用 |
| 15 | ST-DADGAT: cross-subject emotion recognition with dynamic graph attention | BSPC 2025, Vol.110:108231 · 代码 `github.com/cvmdsp/ST-DADGAT` | 开源动态 GAT + 域适应基线**（对抗判别器复用来源）** |

### 阅读排期

| 周 | 任务 |
|---|---|
| 第 1 周 | #1 EmT、#3 FreqDGT、#12 LibEER（同时开始装代码） |
| 第 2 周 | #2 BGAGCN-MT、#8 MAT、#5 EEG Conformer、#11 EEGain |
| 第 3 周 | 其余泛读文献，边写 related work 边读 |

---

## 4. 实验设计（MVP，一周内定死）

### 4.1 数据集

- **主**：SEED（15 被试 / 62 通道 / 3 类）、SEED-IV（15 被试 / 62 通道 / 4 类）
- **砍**：DEAP（近年顶刊用得少、结果饱和）
- **可选加分**：SEED-V 或 SEED-VII 作跨数据集泛化目标（差异化好讲）

> ✅ **数据状态（2026-10-26 核实）**：数据已在本地 `E:\AAA_scientific_studies\datas\`，**无需再申请**。
> 具体清单与格式见 [data/README.md](../data/README.md)。
> ⚠️ 更正：官方并无 "SEED-VI" 这一数据集，7 类情绪数据集正确名称是 **SEED-VII**（20 被试，2025 发布）；
> 本地现有的是 SEED（多版本预处理）、SEED-IV（压缩包）、DEAP、SEED-VIG。

### 4.2 协议（三张表）

| 表 | 协议 | 折数 | 作用 |
|---|---|---|---|
| **主表** | LOSO 跨被试 | SEED / SEED-IV 各 15 折 × ≥3 种子 | 泛化故事的核心 |
| 辅表 | 前 9 试次训练 / 后 6 试次测试 | LibEER 标准 | 与文献可比 |
| 辅表 | 跨 session（SEED 1+2 → 3） | 1 次训练 | 泛化主张必选 |
| 可选 | 跨数据集 / 源被试数量曲线（14 / 10 / 5） | — | 便宜、说服力强 |

### 4.3 预处理

带通滤波 → 降采样 → 1s 滑窗 → STFT（Hanning）→ 5 频段 DE → 按试次 z-score。

- 直接用 **LibEER 管线**起步
- 所有基线共用同一套 DE 特征（EmT 用原始信号则单独标注）

### 4.4 基线（8 个核心，全开源可复现）

`SVM` · `DGCNN` · `RGNN` · `TSception` · `Transformer` · `EEG Conformer` · `EmT` · `FreqDGT`

- **加强**（时间允许）：BSGNet、MSFR-GCN、MAT
- ⚠️ **BGAGCN-MT 无开源代码** → 用文献数字 + 讨论，**不自行复现**（复现必然低于其自报值，会被用来攻击对比表不公平）
- ⚠️ **全部基线同协议自行复现，不抄文献数字**（引用 EEGain 论证其必要性）

### 4.5 消融（5 个）

1. 三合一邻接拆分（先验 / FC / 可学习 各自贡献）
2. 逐频段独立图 **vs** 全频段共享单图
3. **SupCon × MMD 2×2 四格**（分开而非打包移除）
4. 两正则项各自开 / 关
5. GNN / Transformer 深度扫描 + 独立 vs 共享 Transformer

### 4.6 三个便宜必做实验（合计 ~1.5 周，顶回最致命质疑）

| 实验 | 顶回的质疑 | 成本 |
|---|---|---|
| ① 对抗变体对照（DANN，复用 ST-DADGAT 判别器） | "不做对抗是逃避强基线" | 3 天 |
| ② SupCon × MMD 四格 | "打包消融无法区分贡献" | 1 天 |
| ③ 参数量 / FLOPS / 训练时长表 | "轻量"无证据 | 2 天 |

### 4.7 统计方案

- ✅ 以**每被试平均准确率**为单位（n=15）做**配对 Wilcoxon + Holm-Bonferroni 校正**
- ❌ **删除折级 Welch t 检验**——45 折是同一批被试的重复切分，折间不独立，属伪重复（pseudoreplication）
- LOSO 表附每被试箱线图；每类 F1 + 混淆矩阵（SEED-IV 4 类不平衡）
- 随机种子 ≥3，报 mean ± std 与极差

### 4.8 目标数字（诚实设定）

| 数据集 / 协议 | 目标 | 说明 |
|---|---|---|
| SEED LOSO | **86% – 90%** | 与 EmT / FreqDGT 自复现值持平，std 更小 |
| SEED-IV LOSO | 76% – 82% | — |
| SEED 主体依赖 | 95% – 97% | **封顶**：报 99%+ 会引发泄漏怀疑 |
| SEED-IV 主体依赖 | 88% – 92% | — |
| 参数量 | ≈ 60% of EmT/FreqDGT | 轻量卖点 |

> **主结果表以 LOSO 为首。**

### 4.9 实验结果图表（写论文必需，跑实验时就要落盘）

完整清单见 [docs/figure_plan.md](../docs/figure_plan.md)。核心结论：

| 图 | 作用 | 必需产物 |
|---|---|---|
| Fig.1 框架图 | 30 秒看懂方法 | 手绘 |
| Fig.2 每被试箱线图 | 证明方差更小 | `per_subject` 指标 |
| Fig.3 混淆矩阵 | 看类别偏置 | `predictions.npy` |
| Fig.4 消融柱状图 | 支撑三条贡献 | 消融结果 |
| Fig.5 逐频段邻接热力图 | **可解释性核心** | `adjacency.npy (5,62,62)` |
| Fig.6 频带门控权重 | 频带差异证据 | `band_gates.npy` |
| Fig.7 t-SNE | 类间分离 | `features.npy` |
| Fig.8 参数量-FLOPS-Acc | 轻量卖点 | `params/flops` |

> ⚠️ **铁律**：每个实验必须保存 `metrics.json` + `predictions.npy` + `labels.npy`；
> 本方法额外保存 `features.npy` / `band_gates.npy` / `adjacency.npy`。
> **只为准确率跑实验 = 白跑**，因为混淆矩阵、t-SNE、可解释性图事后都补不出来。

---

## 5. 风险与对策

| 风险 | 对策 |
|---|---|
| "A+B+C 拼接"质疑 | 组件对照表（§2.3）+ 三条贡献各配消融 + 引言逐条引用 FreqDGT / MSFR-GCN / BGAGCN-MT |
| LOSO 波动大（std 15–20%） | 全基线自复现；只要求"持平"不要求"超过"；多种子 + 被试级检验 |
| 训练不稳定 | GNN 2 层；原型 EMA 更新；梯度裁剪 + 学习率预热；开发顺序严格为 **ERM → 正则 → 泛化损失**，每个辅助损失可独立关闭 |
| 损失权重无敏感性分析 | 4 个权重各扫 3–4 档画曲线 |
| 身份泄漏嫌疑 | 协议逐字写清 + 报告"同特征分类被试身份"的自检准确率 |
| 1s 窗口内 FC 不可信 | FC 改为**试次内跨窗口**或 shrinkage PCC，写进方法节 |
| 工作超期 | 固定顺序 SEED → SEED-IV →（SEED-VII）；从开源代码起步；每完成一个实验立即写入 IEEE 双栏草稿 |
| 消融不显著（各 <1%） | **预设退路**：重新定位为效率 / 稳定性 / 可解释性贡献（已有参数量对比表支撑） |

---

## 6. 投稿与时间线（2026-10-25 起）

| 时间 | 任务 |
|---|---|
| **第 1 周** 10/26–11/1 | 提交 SEED/SEED-IV 许可申请 · 拉 LibEER/EmT/FreqDGT/EEG Conformer/ST-DADGAT 代码 · 搭环境 · **写好 4 页 EMBC 草稿框架 + 全部图表占位**（IJCNN 版随实验扩容） |
| **第 2–3 周** 11/2–11/15 | LibEER 管线跑通 DE 特征 · SEED 主体依赖基线复现 |
| **第 4–5 周** 11/16–11/30 | EmT / FreqDGT LOSO 复现（SEED + SEED-IV）<br>⚠️ 若 FreqDGT 仓库 2 周跑不通 → 叙事切换为"共享图 + 频段门控融合"并以其为唯一主卖点 |
| **第 6–7 周** 12/1–12/14 | 实现 BADG-Former 主干（ERM → 图正则 → 泛化损失） |
| **12/15 关卡** | SEED LOSO ≥85 **且** ≥ EmT/FreqDGT 自复现均值 → 投 **IJCNN（1/31 截稿）**<br>否则 12/20 前转 **EMBC 4 页版（1/24 截稿）**，或等 ICONIP |
| 12/16–1/20 | 消融 + 三个必做实验 + 补充实验 + 写 IEEE 双栏全文（写作与实验并行，每周跑一次完整回归表防配置崩坏） |
| **1/24 或 1/31** | 投稿 **EMBC** 或 **IJCNN**（二选一） |
| 拒稿后 | ICONIP 2027 / PRCV 2027（5–6 月截稿） |

### 目标会议

| 会议 | CCF | 截稿 | 通知 | 会议 | 篇幅 |
|---|---|---|---|---|---|
| **IJCNN 2027** | C | 2027-01-31 | ~3–4 月 | 2027-06-14~18 开普敦 | 6–8 页双栏 |
| **EMBC 2027** | — | 2027-01-24 | ~5 月 | 2027-07-11~15 新加坡 | 4 页 |
| ICONIP 2027 | C | ~2027-05/06 | 晚于 7 月 | — | 12–15 页 |
| PRCV 2027 | C | ~2027 春末 | 晚于 7 月 | — | LNCS |

### 🚨 四条红线

1. **EMBC（1/24）截稿早于 IJCNN（1/31）** → "IJCNN 拒后改投 EMBC 2027"**物理上不可能**
2. 同一稿件同时投 IEEE 两会 = **违规双投**，只能二选一（12/15 决定）
3. **IJCNN 双盲** → 正文不写开源地址，用匿名链接（anonymous.4open.science），自引匿名化，否则 desk reject
4. 所有会议日期**投稿前到官网核实**（本文日期为调研时点信息）

---

## 7. 执行清单（按周）

### 第 1 周（10/26–11/1）
- [ ] 提交 SEED / SEED-IV 数据许可申请（SJTU）
- [ ] `git clone` LibEER / EmT / FreqDGT / EEG Conformer / ST-DADGAT
- [ ] 搭建 Python 环境（PyTorch + torch-geometric + mne）
- [ ] 建项目目录骨架
- [ ] 写 4 页 EMBC 草稿框架（Abstract / Intro / Method / Experiments 占位 + 全部图表占位）
- [ ] 精读 EmT、FreqDGT、LibEER

### 第 2–3 周
- [ ] LibEER 管线跑通，产出 SEED DE 特征
- [ ] SEED 主体依赖：SVM / DGCNN / RGNN / TSception / Transformer 复现
- [ ] 精读 BGAGCN-MT、MAT、EEG Conformer、EEGain

### 第 4–5 周
- [ ] EmT LOSO 复现（SEED + SEED-IV）
- [ ] FreqDGT LOSO 复现（含跑不通的降级预案）
- [ ] 实现三合一邻接 + GCN 空间编码

### 第 6–7 周
- [ ] BADG-Former 主干（纯 ERM）
- [ ] 加图正则（ℓ₂,₁ + 变化速率）
- [ ] 加 SupCon + 原型对齐
- [ ] SEED LOSO 首轮结果

### 12/15 关卡
- [ ] SEED LOSO ≥85 且 ≥ 基线均值？

---

## 8. 复现与验证

- **每周回归**：固定脚本跑完整基线 + 本方法（一个数据集一个协议），跟踪 EmT / FreqDGT 复现数字是否漂移
- **投稿前检查单**：
  - [ ] 双盲合规（无作者信息、无公开仓库链接、自引匿名化）
  - [ ] 统计检验为被试级配对 + Holm 校正
  - [ ] 组件对照表（§2.3）
  - [ ] 参数量 / FLOPS / 时长表
  - [ ] 3 个定量可解释指标
  - [ ] 协议逐字描述 + 泄漏自检
  - [ ] 每类 F1 + 混淆矩阵 + 每被试箱线图
  - [ ] 代码匿名链接可用

---

## 附录 A：调研方法说明

- 5 路并行检索：Transformer 方向 / 图网络方向 / 数据集与协议 / 前沿趋势 / C 会门槛
- 推荐论文全部经 IEEE Xplore / DBLP / PubMed / MDPI / ScienceDirect / arXiv 交叉核实标题、卷期、DOI
- 另经审稿人视角批判一轮，本方案已吸收其修正：投稿链时间线、统计伪重复、FC 窗口估计、SupCon/MMD 拆分消融、BGAGCN-MT 不自行复现、SHAP 砍掉、主模型配置拍板
- **文献数据核对日期：2026-10-25**，投稿前需复查会议日期与最新 SOTA

