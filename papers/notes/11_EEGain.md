# 11 · EEGain: Evaluation in EEG Emotion Recognition — State-of-the-Art Review and Unified Framework

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | arXiv:2505.18175 (2025) |
| 代码 | https://github.com/EmotionLab/EEGain |
| 本地 PDF | ✅ `E:\AAA_scientific_studies\codes\yunDCoT\papers\2505.18175_eegain_survey_2025.pdf` |
| 优先级 | 泛读（**引言 gap 的核心引用**） |
| 状态 | ☐ 未读 |

## 一句话结论

复现了 **216 篇（2018–2023）** EEG 情绪识别论文，证明：**协议不一致、预处理不一致、大量基线数字不可复现**（例如 TSception 低 2–3%，EEGNet 在 SEED-IV LOSO 下接近机会水平）。

## 为什么这是本论文的"叙事地基"

我们的方案不追求超过 SOTA，而是主张"**严格协议 + 公平复现本身即贡献**"。EEGain 提供了这个主张的权威证据：

- 文献报告的 SEED LOSO 从 55% 到 93%，**差异主要来自协议而非方法**
- 直接抄文献数字做对比表是**不可靠的**
- 统一框架下重跑基线，排名会变化

## 可直接引用的论点

1. "现有文献的跨被试结果不可直接比较"
2. "我们所有基线在同一协议、同一预处理下自复现"
3. "我们报告被试级统计检验，而非仅折均值"

## 关键事实（写引言时用）

| 事实 | 用途 |
|---|---|
| 复现 216 篇论文 | 说明覆盖面 |
| TSception 低 2–3% | 证明文献数字偏高 |
| SEED-IV LOSO 下 EEGNet ≈ 机会水平 | 证明协议差异可以完全改变结论 |

## 与本方法的关系

- 它不是方法论文，是**方法学论文** → 放在 Introduction 的 gap 段与 Experiments 的 protocol 说明
- 我们的实验设计（双协议、自复现基线、被试级检验）直接响应它的呼吁

## 疑问 / 待验证

- [ ] 它统一的协议具体是哪几种（LOSO / LOTO / 前 9 后 6）
- [ ] 它复现的模型清单里有没有 DGCNN / RGNN / TSception 的**统一协议数字**——如果有，可作为我们自复现结果的交叉验证
- [ ] 它的代码库能否直接复用其数据划分

## 引用位置

- [x] Introduction（gap）
- [x] Experiments（protocol 论证）
- [x] Discussion（局限性）

