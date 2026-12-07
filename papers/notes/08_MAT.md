# 08 · MAT: Learning Domain- and Class-Disentangled Prototypes for Domain-Generalized EEG Emotion Recognition

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | IEEE TAFFC 2025（Early Access，Xplore doc 11714476） |
| arXiv | 2509.01135 |
| 代码 | https://github.com/WuCB-BCI/MAT （**未拉取，按需**） |
| 本地 PDF | ❌ 需下载 |
| 优先级 | 泛读，但**是跨被试模块的直接来源** |
| 状态 | ☐ 未读 |

## 一句话结论

用**域-类解耦原型 + MMD 层级域聚合 + 自适应原型更新 + 成对学习**做**无对抗**的域泛化，数据集覆盖 SEED / SEED-IV / SEED-V / SEED-VII。

## 方法要点（调研已确认）

- **域-类解耦原型**：每个域、每个类维护一个原型
- **MMD 层级域聚合**：聚合成"超域"（hyper-domain）
- **自适应原型更新**：EMA 式更新
- **成对学习策略**
- **无对抗**

## 为什么对我们最重要

这是 BADG-Former **跨被试模块的直接模板**：
- 我们的 `类原型 EMA 更新 + MMD/余弦对齐` 照它实现
- 它证明了"无对抗"路线在顶刊可行 → 可以正面回应"为什么不做对抗"
- SEED-VII 是它用的数据集之一，**注意：这说明 SEED-VII 确实存在**（你手头的"SEED-VI"应为 SEED-V 或 SEED-VII）

## 关键数字

（阅读时填入；它的 SEED/SEED-IV LOSO 是我们原型模块的效果上限参照）

| 数据集 / 协议 | 本文 |
|---|---|
| SEED LOSO | 待填 |
| SEED-IV LOSO | 待填 |

## 与本方法（BADG-Former）的差异

- 它是**域泛化框架**，图结构不是重点（待确认是否用图）
- 我们是"图 + Transformer"主干 + 原型对齐作为辅助模块
- 我们的原型对齐是**组件级复用**，不是全文照搬 → 引用要清楚

## 复现注意

- 代码仓库 `github.com/WuCB-BCI/MAT` 未拉取；若要作为基线需先评估时间
- 按 plan.md：**MAT 是"基线候选"而非必比基线**，时间不够时只做组件对照表

## 疑问 / 待验证

- [ ] 原型是按域维护还是全局维护？跨被试训练时源域有几个？
- [ ] MMD 作用在原型上还是特征上？
- [ ] EMA 动量取多少？（我们直接沿用可省调参）
- [ ] SEED-VII 的申请方式（若要用第三个数据集）

