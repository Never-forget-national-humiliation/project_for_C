# 必读论文索引（15 篇）

> 全部经 DOI / 卷期交叉核验（2026-10-25）。**精读 3 篇优先**。
> 状态列自己更新：☐ 未读 / ◐ 在读 / ☑ 已读 / ★ 已复现
> **2026-11-15 更新**：15 篇 PDF 已全部就位，位于 `papers/` 根目录（详见 [`../00_论文清单.md`](../00_论文清单.md)）。

## 精读（决定方案成败）

| # | 论文 | 出处 | 为什么关键 | 本地 PDF | 状态 |
|---|---|---|---|---|---|
| 01 | [EmT](01_EmT.md) | IEEE TNNLS 2025 | 图+Transformer 跨被试 SOTA，**必须复现对比** | ✅ `papers/01_EmT.pdf` | ☐ |
| 02 | [BGAGCN-MT](02_BGAGCN-MT.md) | IEEE TAFFC 2024 | 顶刊"图+Transformer"模板，写作与表格对照 | ✅ `papers/Bridge Graph Attention Based ...pdf` | ☐ |
| 03 | [FreqDGT](03_FreqDGT.md) | arXiv 2506.22807 / IEEE MIND 2025 | **本方法起跑线**，必须逐条差异化 | ✅ `papers/FreqDGT Frequency-Adaptive ...pdf` | ☐ |

## 方法参考（按需精读）

| # | 论文 | 出处 | 用途 | 本地 PDF | 状态 |
|---|---|---|---|---|---|
| 04 | [HN-DGTS](04_HN-DGTS.md) | IEEE TNNLS 2024 | 动态图卷积+时间自注意力范式 | ✅ `papers/Hybrid Network Using ...pdf` | ☐ |
| 05 | [EEG-Conformer](05_EEG-Conformer.md) | IEEE TNSRE 2023 | 时间 Transformer 模板 + 基线 | ✅ `papers/05_EEG_Conformer.pdf` | ☐ |
| 06 | [BF-GCN](06_BF-GCN.md) | IEEE TNNLS 2025 | 先验图+数据驱动图融合来源 | ✅ `papers/06_BF-GCN.pdf` | ☐ |
| 07 | [GDDN](07_GDDN.md) | IEEE TAFFC 2024 | 图级域解耦，related work 必引 | ✅ `papers/GDDN Graph Domain ...pdf` | ☐ |
| 08 | [MAT](08_MAT.md) | IEEE TAFFC 2025 | **原型对齐模块直接来源** | ✅ `papers/08_MAT.pdf` | ☐ |
| 09 | [AMDET](09_AMDET.md) | IEEE TAFFC 2024 | 少通道轻量 Transformer | ✅ `papers/AMDET Attention Based ...pdf`（arXiv 预印本） | ☐ |
| 10 | [ST-SHAP](10_ST-SHAP.md) | J. Neurosci. Methods 2025 | 可解释性章节写法 | ✅ `papers/ST-SHAP A hierarchical ...pdf` | ☐ |

## 方法学 / 协议（写引言和实验设计必用）

| # | 论文 | 出处 | 用途 | 本地 PDF | 状态 |
|---|---|---|---|---|---|
| 11 | [EEGain](11_EEGain.md) | arXiv 2505.18175 | **协议不一致、数字不可复现**的核心引用 | ✅ `papers/11_EEGain.pdf` | ☐ |
| 12 | [LibEER](12_LibEER.md) | IEEE TAFFC 2025 | SEED 协议事实标准 + 基线库 | ✅ `papers/12_LibEER.pdf` | ☐ |
| 13 | [Subject-Identity-Confounds](13_Subject-Identity-Confounds.md) | Sensors 2026 | 身份泄漏证据，LOSO 必报理由 | ✅ `papers/13_SubjectIdentityConfounds.pdf` | ☐ |
| 14 | [Transformers-in-EEG-Review](14_Transformers-in-EEG-Review.md) | Sensors 2025 | 入门综述，术语对齐 | ✅ `papers/14_TransformersInEEG_Review.pdf` | ☐ |
| 15 | [ST-DADGAT](15_ST-DADGAT.md) | BSPC 2025 | 动态 GAT + 域适应基线（对抗判别器复用） | ✅ `papers/Cross-subject emotion recognition ...pdf` | ☐ |

## 阅读排期建议

| 周 | 读什么 |
|---|---|
| 第 1 周 | 01 EmT、03 FreqDGT、12 LibEER（同时装代码） |
| 第 2 周 | 02 BGAGCN-MT、08 MAT、05 EEG Conformer、11 EEGain |
| 第 3 周 | 其余，边写 related work 边读 |

## 本地额外的相关 PDF（不在 15 篇内，但有用）

已归集到 `papers/补充文献/`（13 篇）：

- `B1` MoGE —— 无对抗图 ERM 跨被试，审稿人可能拿来质疑"为什么不做对抗"
- `B2` Data leakage in deep learning studies of translational EEG —— 泄漏证据补充
- `B3` Impact of Trial-wise and Test Data Leakage —— 同上
- `B4` A Novel Conditional Adversarial DA Network —— 条件对抗 DA 的 SOTA 数字来源
- `B5` DGCNN 原始论文 · `B6` EmotionMeter（SEED-IV 原始，引用必用）· `B7` DEAP 原始
- `B8` DANN（对抗变体对照实验的理论来源）· `B9` DE 特征原始出处
- `B10` BN-BrainTF · `B11` Fourier Adjacency Transformer —— 图+Transformer 的其他变体
- `B12` **SEED 原始论文（TAMD 2015）** · `B13` **TSception** —— EMBC 草稿 References 会用到

已归集到 `papers/方法组件/`（8 篇）：RGNN、MSFR-GCN、SupCon、GCN、GAT、GATv2、Transformer、MMD。

> ⚠️ 题录更正（写 BibTeX 前必看）：RGNN 是 **TAFFC 2022** 不是 TNNLS 2020；BSGNet / SEED-VII 仍需订阅；若干题名简写与年份修正见 [`../00_论文清单.md`](../00_论文清单.md) §5–6。

