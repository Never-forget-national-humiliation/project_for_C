# 05 · EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | IEEE TNSRE 2023, 31: 74–85 |
| DOI | 10.1109/TNSRE.2022.3230250 |
| 代码 | https://github.com/eeyhsong/EEG-Conformer （**已拉到 `code/baselines/EEG-Conformer`，本机改造版**） |
| 本地 PDF | ✅ `E:\AAA_scientific_studies\papers\EEG_Conformer_Convolutional_Transformer_for_EEG_De_0_1775876061643.pdf` |
| 优先级 | 泛读（但**必比基线**） |
| 状态 | ☐ 未读 |

## 一句话结论

**1D 时间卷积 → 空间卷积 → 池化降采样 → 位置编码 → 多头自注意力 → 紧凑分类器**，是 EEG 领域最标准的 Transformer 编码模板，也是 C 会审稿人默认要求的对比基线。

## 方法要点

- 卷积模块：时间卷积 + 通道卷积 + 平均池化（降采样，减少 token 数）
- Transformer 模块：标准多头自注意力 + 位置编码
- 分类头：紧凑的线性层
- **可解释性**：注意力可视化

## 实验设置

| 项 | 内容 |
|---|---|
| 数据集 | BCI IV-2a/2b、SEED（本机改造版做 SEED 1 秒分段 5 折） |
| 协议 | subject-dependent 5 折 |
| 参考结果 | 本机改造版报告 **95.30%**（SEED 1s 5fold） |

## 对 BADG-Former 的价值

1. **时间编码器直接采用其结构**（卷积降采样 + 位置编码 + MHSA），这也是我们"频段共享 Transformer"的基础
2. 是审稿人默认要求的必比基线
3. 它的"卷积先降采样再 Transformer"思路能显著减少参数量，正好支撑我们的轻量卖点

## 复现注意（详见 docs/repo_notes.md）

- 原 README 要求 torch 1.12 → **4090 跑不了**（预编译只到 sm_86），用主环境 torch 2.1
- 报 `einsum subscripts must be a string` → `pip install --upgrade einops`
- SEED 标签需 `label - 1` 转 0 索引
- 脚本顶部硬编码 Windows 路径 → `run_conformer_seed.sh` 会自动替换
- 🔴 **GPL-3.0**：BADG-Former 代码严禁并入该仓库

## 与本方法（BADG-Former）的差异

- 它是**纯时间 Transformer**，没有图结构；我们是"图（空间）+ Transformer（时间）"
- 它没有跨频段建模；我们逐频段建图 + 频段门控融合
- 它是 subject-dependent 5 折；我们主表是 LOSO

## 疑问 / 待验证

- [ ] 本机改造版 95.30% 是哪个协议下的？（前 9 后 6？随机 5 折？）必须写清楚，否则不能进对比表
- [ ] 它的注意力可视化能否直接复用到我们的"频段注意力"图？

