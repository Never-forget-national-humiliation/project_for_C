# 02 · BGAGCN-MT: Bridge Graph Attention Based Graph Convolution Network With Multi-Scale Transformer

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | IEEE Transactions on Affective Computing (TAFFC) 2024, 15(4): 2042–2054 |
| DOI | 10.1109/TAFFC.2024.3394873 |
| 代码 | ❌ 无开源代码（**这也是我们决定不自行复现它的原因**） |
| 本地 PDF | ❌ 需下载 |
| 优先级 | **精读** |
| 状态 | ☐ 未读 |

## 一句话结论

用**桥式图注意力（bridge graph attention）缓解 GCN 的过平滑**，再叠**多尺度 Transformer** 捕捉全局依赖，是顶刊上"图+Transformer"组合的标准模板。

## 方法要点（调研已确认）

- 空间：**桥式图注意力 GCN**——通过跨层桥接连接，缓解深层 GCN 的过平滑（over-smoothing）
- 时间：**多尺度 Transformer**——1D 多尺度卷积 + 多头自注意力
- 数据集：SEED / SEED-IV / DREAMER
- 协议：**被试相关 + 被试无关双协议**（这点值得学，我们也要双报）

## 实验设置

| 项 | 内容 |
|---|---|
| 数据集 | SEED、SEED-IV、DREAMER |
| 协议 | subject-dependent + subject-independent |
| 表格结构 | **本方案实验表格的对照模板** |

## 关键数字

（自行阅读填入；不抄数字，只记量级）

| 数据集 / 协议 | 本文 | 备注 |
|---|---|---|
| SEED / SEED-IV | 待填 | |

## 可借鉴点

1. **过平滑问题**：它用桥接解决，我们用"只堆 2 层 GCN"规避 —— 写方法时要说明这个设计选择
2. **双协议报告**：subject-dependent + subject-independent 都报，正是我们计划的做法
3. **论文结构**：TAFFC 的图表组织方式可直接套用到 IJCNN/EMBC 稿
4. 多尺度 Transformer 的 1D 多尺度卷积降采样思路可用于我们的时间编码器

## 与本方法（BADG-Former）的差异

| 维度 | BGAGCN-MT | 我们 |
|---|---|---|
| 图 | 单图，桥式注意力 | **逐频段 5 张图**，三合一邻接 |
| 过平滑 | 桥接结构解决 | 限制 2 层 + 图正则 |
| 时间 | 多尺度 Transformer | 频段共享 Transformer（轻量） |
| 泛化 | 未专门设计 | SupCon + 类原型对齐（无对抗） |
| 可解释 | 未强调 | 图稀疏度/变化率/脑区重叠率三指标 |

## 复现注意

- **无开源代码** → 按 plan.md 的决定：**用文献数字 + 讨论，不自行复现**
- 若审稿人要求对比，引用其自报数字并注明"未开源，未复现"

## 疑问 / 待验证

- [ ] "桥式"具体是 skip connection 还是跨层图注意力？
- [ ] 它的图是静态还是动态？如果是动态，与我们的动态图差异在哪？
- [ ] SEED-IV 用的是 4 分类全部 session 吗？

