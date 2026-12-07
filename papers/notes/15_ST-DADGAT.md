# 15 · ST-DADGAT: Cross-subject Emotion Recognition with Domain Adaptation and Dynamic Graph Attention

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | Biomedical Signal Processing and Control (BSPC) 2025, Vol. 110: 108231 |
| DOI | 10.1016/j.bspc.2025.108231 |
| 代码 | https://github.com/cvmdsp/ST-DADGAT （**已拉到 `code/baselines/ST-DADGAT`**） |
| 本地 PDF | ❌ 需下载 |
| 优先级 | 泛读 |
| 状态 | ☐ 未读 |

## 一句话结论

**MRCL 多尺度残差卷积 + TSRL 时间自注意力 + DGAT 动态图注意力（GATv2）+ MMD 域适应损失**，跨被试 SEED 84.68% / SEED-IV 74.97%。

## 对本项目的两个用途

### 用途 1：MMD 域适应损失的实现参考
我们的"无对抗类原型对齐"用到 MMD。这份代码里的 MMD 实现可以直接对照。

### 用途 2：**对抗变体对照实验**的判别器来源
我们的核心主张之一是"不做对抗更稳"。要证明这一点，需要一个对抗分支作为对照。
ST-DADGAT 的 DA 部分（判别器 + 梯度反转）可以复用。

## ⚠️ 复现成本警告

| 缺什么 | 后果 |
|---|---|
| **无训练脚本**（仓库只有 `ST-DADGAT.py` 模型定义） | 数据加载、训练循环全要自己写 |
| **MMD 域适应损失缺失** | 核心模块要按论文自行实现 |
| LOSO 协议 | 要自己搭 |
| 通道坐标 xlsx | 第 8 行硬编码 `C:/Users/hbu/Desktop/seed_channel.xlsx`，需自备 62 导 3D 坐标 |

→ **文献的 84.68% / 74.97% 无法直接复跑**。
→ 按 plan.md：时间紧时降级为"文献数字 + 讨论"，**不强行复现**。

## 与本方法（BADG-Former）的差异

| 维度 | ST-DADGAT | 我们 |
|---|---|---|
| 泛化 | **对抗 + MMD 域适应**（需目标域数据，transductive） | **无对抗**，仅源域原型对齐（inductive） |
| 图 | DGAT（GATv2）单图 | 逐频段 5 张图 + 三合一邻接 |
| 时间 | 时间自注意力 | 频段共享 Transformer |
| 可解释 | 无 | 三个定量图指标 |

> **重要区别**：它需要目标被试的无标签数据（转导式）；我们是归纳式（无需目标域数据）。写论文时这是我们的优势。

## 疑问 / 待验证

- [ ] 它的 84.68% 是 inductive 还是 transductive？（若 transductive，不能与我们的数字直接比）
- [ ] MMD 作用在哪个层？
- [ ] 判别器结构能否直接拿来做我们的对抗变体？

