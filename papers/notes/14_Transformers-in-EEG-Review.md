# 14 · Transformers in EEG Analysis: A Review of Architectures and Applications

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | Sensors (MDPI) 2025, 25(5): 1293 |
| DOI | 10.3390/s25051293 |
| 代码 | 无（综述） |
| 本地 PDF | ✅ `E:\AAA_scientific_studies\codes\yunDCoT\A Review of Architectures and Applications in Motor Imagery, Seizure, and Emotion Classification.pdf` |
| 优先级 | 泛读（**related work 第一遍引用**） |
| 状态 | ☐ 未读 |

## 一句话结论

系统梳理 EEG 领域的 Transformer 架构，分成**四类**：时序 Transformer、ViT 类、图注意力类、混合架构，覆盖运动想象 / 癫痫 / 情绪三个任务。

## 对 BADG-Former 的价值

1. **术语对齐**：确定我们该把自己归到哪一类（"混合架构：图注意力 + 时序 Transformer"）
2. **related work 的第一段**可以直接按它的分类框架组织
3. 它引用的论文列表是扩充 related work 的矿脉

## 四类架构（写 related work 用）

| 类别 | 代表 | 我们的位置 |
|---|---|---|
| 时序 Transformer | EEG Conformer 等 | 我们借用其时间编码器 |
| ViT 类 | 把 EEG 当图像切 patch | 不用 |
| 图注意力类 | GAT / 图 Transformer | 我们的空间编码 |
| **混合架构** | 图 + Transformer 组合 | ✅ **我们属于这一类** |

## 可借鉴点

- 把"图 + Transformer 混合"的已有工作列全，挑出与我们最像的 3–5 篇重点对比（FreqDGT、EmT、BGAGCN-MT、HN-DGTS、BN-BrainTF）
- 它的分类图可以直接改画成我们的 related work 结构图

## 疑问 / 待验证

- [ ] 它有没有覆盖 2025 年的 FreqDGT / EmT？（如果是 2025 年初的综述，可能没有）
- [ ] 它列出的"混合架构"论文里，有没有逐频段建图的？（若有，我们的新颖性要重新定位）

