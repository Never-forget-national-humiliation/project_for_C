# 01 · EmT: A Novel Transformer for Generalized Cross-Subject EEG Emotion Recognition

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | IEEE TNNLS 2025, 36(6): 10381–10393 |
| DOI / arXiv | 10.1109/TNNLS.2025.3552603 / arXiv:2406.18345 |
| 代码 | https://github.com/yi-ding-cs/EmT （**已拉到 `code/baselines/EmT`**） |
| 本地 PDF | ❌ 未找到，需下载 |
| 优先级 | **精读（最高）** |
| 状态 | ☐ 未读 |

## 一句话结论

把 EEG 的**时间维构图（TGC）+ 残差多视角金字塔 GCN（RMPG）+ 时间上下文 Transformer（TCT）**串起来做跨被试情绪识别，同时支持分类与回归，是"图+Transformer"跨被试方向的 SOTA 基线，且代码开源。

## 方法要点（调研已确认）

- 输入：SEED 系列原始 EEG → 自带 7 频段 Chebyshev 滤波 → 20 s 滑窗（0.8 重叠）→ 2 s 子窗 → rPSD 特征
- 构图的创新点：**TGC（Temporal Graph Construction）**——不是按电极空间距离建图，而是按**时间维**构建图
- 空间编码：**RMPG**——残差多视角金字塔 GCN，多尺度感受野
- 时间编码：**TCT**——时间上下文 Transformer
- 输出：分类分支 / 回归分支（回归用于 MAHNOB-HCI，本项目用不到）
- 损失：分类用交叉熵；回归用 CCC 类损失

## 实验设置

| 项 | 内容 |
|---|---|
| 数据集 | SEED、FACED、THU-EP（分类）；MAHNOB-HCI（回归） |
| 协议 | **leave-one-subject-out（LOSO）** 为主 |
| 基线 | DGCNN、RGNN、BiDANN、TSception 等 |
| 指标 | Accuracy |

## 关键数字

（阅读时填入本文表格；**注意：必须自己复现，不能直接抄**）

| 数据集 / 协议 | 本文 | 备注 |
|---|---|---|
| SEED LOSO | 待填 | 文献区间 55–93%，务必看清划分细节 |
| SEED-IV LOSO | 待填 | |

## 可借鉴点

1. **TGC 的构图思路**可以直接对照我们的"逐频段三合一邻接"——审稿人一定会问两者区别
2. **RMPG 金字塔多尺度**可与我们的 2 层 GCN 对比（我们故意用浅层防过平滑）
3. **无 PyG 依赖，纯 torch 手写 GCN**——复现成本低，可直接跑
4. 分类/回归双分支的工程结构可参考其代码组织

## 与本方法（BADG-Former）的差异

- **它做了什么我们没有**：时间维构图 TGC、多尺度金字塔、分类+回归统一框架
- **我们做了什么它没有**：逐频段独立建图、图稀疏正则 + 拓扑变化速率正则、跨频段门控融合、频段共享 Transformer（轻量）、无对抗类原型对齐
- **审稿人可能问**：「你和 EmT 都是图+Transformer，差别在哪？」→ 用组件对照表回答（plan.md §2.3）

## 复现注意（来自 docs/repo_notes.md）

- 必须 `cd classification/` 内运行
- 硬编码 `D:\DingYi\...` 路径必须用 `--data-path` 覆盖
- 必须 CUDA，无卡模式跑不了
- 首次预处理 CPU 密集，1–2 小时

## 疑问 / 待验证

- [ ] TGC 的图是每个样本一张还是每个 batch 一张？与我们的动态图更新频率有何不同？
- [ ] RMPG 的"多视角"具体指哪些视角（频段？时间尺度？电极子集？）
- [ ] 它在 SEED-IV 上的 4 分类是否用了全部 3 个 session？

