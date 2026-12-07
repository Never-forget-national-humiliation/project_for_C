# EMBC 4 页草稿框架

> 目标会议：IEEE EMBC 2027（截稿约 2027-01-24，4 页）
> 用途：**12/15 关卡前先有可投稿件**；若 IJCNN 路线失败，直接转投此版
> 写作语言：正文英文，本文件的方括号提示用中文
> 状态：框架（占位符待填）

---

## 页面预算（EMBC 严格 4 页）

| 部分 | 篇幅 | 内容 |
|---|---|---|
| Title + Abstract | 0.35 页 | 标题、作者、150 词摘要 |
| I. Introduction | 0.6 页 | 背景 → gap → 贡献（3 条） |
| II. Related Work | 0.3 页 | 只写最接近的 5 篇（EmT、FreqDGT、BGAGCN-MT、LibEER、EEGain） |
| III. Method | 1.2 页 | 架构 + 3 个关键公式 + Fig.1 |
| IV. Experiments | 1.2 页 | 数据集/协议 + Tab.1 主结果 + Tab.2 消融 |
| V. Conclusion | 0.2 页 | 结论 + 局限 |
| References | 0.3 页 | 12–15 条 |
| **合计** | **4 页** | 双栏 IEEE 格式 |

> ⚠️ 4 页放不下 3 数据集 + 13 基线 + 7 消融。**必须砍**：
> 只报 SEED + SEED-IV，只报 LOSO 主表，基线 6 个，消融 3 个。

---

## Title

**Band-Adaptive Dynamic Graph Transformer for Cross-Subject EEG Emotion Recognition**

[备选标题]
- BADG-Former: Band-Adaptive Dynamic Graph Transformer for Cross-Subject EEG Emotion Recognition
- Learning Band-Specific Brain Graphs with a Shared Transformer for Cross-Subject Emotion Recognition

> 技巧：EMBC 是工程/医学会议，标题里出现 "Cross-Subject" 比 "Interpretable" 更受青睐。

---

## Authors

[待定：双盲？EMBC 不是双盲，可写真实作者。投稿前核实 2027 规则]

---

## Abstract（150 词，模板）

> 目标：一句话背景 + 一句话 gap + 一句话方法 + 两句话结果 + 一句话意义。

```
Emotion recognition from EEG is Challenging across subjects because
the spatial patterns of emotion-related brain activity vary
substantially between individuals. Existing graph-based methods
typically construct a single graph shared by all frequency bands,
which ignores that [different bands carry different spatial
topologies]. We propose BADG-Former, a band-adaptive dynamic graph
Transformer that (i) builds [a separate graph for each of the five
frequency bands] by fusing a [spatial prior, functional connectivity,
and a learnable adjacency], (ii) [shares one temporal Transformer
across bands] to keep the parameter count low, and (iii) aligns
[class prototypes across subjects] without adversarial training.
On SEED and SEED-IV under leave-one-subject-out evaluation,
BADG-Former achieves [XX.X%] and [XX.X%], [matching or exceeding]
reproduced strong baselines with [~40% fewer parameters]. Ablation
studies confirm the contribution of band-specific graphs and
[topology-change regularization].
```

[填数字时注意：SEED LOSO 目标 86–90%，SEED-IV 76–82%；**不要写 93%+**，会引发泄漏怀疑]

---

## I. Introduction（0.6 页，4 段结构）

### 第 1 段：背景（3–4 句）
- EEG 情绪识别在 BCI 与心理健康监测中的价值
- 跨被试泛化是落地瓶颈

### 第 2 段：现有方法（4–5 句）
- 图神经网络建模电极间关系成为主流 [BF-GCN, RGNN]
- 图 + Transformer 组合是当前最强范式 [EmT, BGAGCN-MT, FreqDGT]

### 第 3 段：Gap（**最关键，3–4 句**）
- **Gap 1**：现有方法**所有频段共享一张图**（FreqDGT 只做频带加权，不独立建图）
- **Gap 2**：动态图普遍是**稠密的**，缺乏稀疏性与时序稳定性约束
- **Gap 3**：强泛化方法多依赖**对抗训练**，训练不稳定且需要目标域数据
- **Gap 4（方法学）**：文献数字不可复现，协议不一致 [EEGain]

### 第 4 段：贡献（3 条，bullet）
1. **逐频段三合一动态图**：每个频段独立融合"电极距离先验 + 功能连接 + 可学习邻接"，并用稀疏正则与拓扑变化速率正则约束
2. **频段共享 Transformer**：五个频段共享一个时间编码器，参数量约为同类方法的 60%
3. **无对抗跨被试对齐**：SupCon + EMA 类原型对齐，训练稳定；并在统一协议下自复现全部基线

> 写作技巧：贡献条目要和后面的消融实验一一对应（Tab.2 的三行）。

---

## II. Related Work（0.3 页，只写 2 段）

### A. Graph Learning for EEG Emotion Recognition
- RGNN / DGCNN / BF-GCN：电极图、先验图
- 指出：单图、不分频段

### B. Graph-Transformer Hybrids and Cross-Subject Generalization
- EmT：时间图 + 金字塔 GCN + Transformer
- BGAGCN-MT：桥式图注意力 + 多尺度 Transformer
- **FreqDGT：频带自适应加权 + 动态图 + 对抗解耦**（最接近，必须明说差异）
- 指出：都未做"逐频段独立建图 + 图结构正则"

> ⚠️ 4 页篇幅下 Related Work 只保留最必要的 5 篇，其余放 Introduction 里带过。

---

## III. Method（1.2 页）

### A. Preprocessing and Features
```
带通滤波 → 1 s 非重叠滑窗 → 5 频段 DE 特征
DE = 1/2 · log(2πe σ²)
X ∈ R^{C×F×T},  C=62, F=5, T=滑窗数
按试次 z-score 归一化
```
[写清：是否用官方特征、窗长、步长、归一化方式——见 plan.md §4.3]

### B. Band-Wise Tri-Factor Graph Construction（**核心 1**）
```
A_f = α1·A_pri + α2·A_FC + α3·A_learn,   f ∈ {δ, θ, α, β, γ}
```
- `A_pri`：电极 3D 坐标的高斯核，`A_pri[i,j] = exp(-||p_i - p_j||² / 2σ²)`
- `A_FC`：试次内跨窗口的 PLV 或 shrinkage PCC，top-k 稀疏化
- `A_learn`：可学习节点嵌入 `E_f ∈ R^{C×d}`，`A_learn = softmax(E_f E_f^T / √d)`
- `α1, α2, α3`：可学习标量（或 softmax 归一化的权重），初值 1/3

> **必须在方法里解释**：为什么 FC 用"试次内跨窗口"而不是"1 秒窗口内"——
> 1 s × 200 Hz 内估计 62×62 的相关矩阵统计上不可靠（审稿人必问）。

### C. Graph Regularization（**核心 2**）
```
L_sparse = ||A_learn||_{2,1}
L_temporal = Σ_t ||A_f(t) - A_f(t-1)||_F²
```
[说明：稀疏 → 可解释的稀疏脑网络；变化速率 → 拓扑稳定，抑制噪声]

### D. Spatial and Temporal Encoding
- 空间：每个频段 2 层 GCN/GAT，时间窗间共享权重
  `H_f^{(l+1)} = σ(D̃^{-1/2} Ã D̃^{-1/2} H_f^{(l)} W^{(l)})`
- 时间：五频段**共享**一个 EEG-Conformer 式编码器
  （1D 卷积降采样 → 位置编码 → 多头自注意力）
- 频段融合：`z = Σ_f g_f · z_f`，`g = softmax(W_g [z_δ; ...; z_γ])`

### E. Cross-Subject Regularization
```
L = L_CE + λ1·L_SupCon + λ2·L_proto + λ3·L_sparse + λ4·L_temporal
```
- `L_SupCon`：批内同类拉近、异类推远
- `L_proto`：每类维护 EMA 原型，跨被试同类原型做 MMD/余弦对齐（照 MAT）
- **不做对抗训练**

### F. Complexity
```
参数量 ≈ [X] M（对比 EmT [Y] M、FreqDGT [Z] M）
FLOPS  ≈ [W] G
```

[Fig.1 架构图占位]

---

## IV. Experiments（1.2 页）

### A. Datasets and Protocols
| 数据集 | 被试 | 通道 | 类别 | 协议 |
|---|---|---|---|---|
| SEED | 15 | 62 | 3 | LOSO（主）+ 前 9 后 6（辅） |
| SEED-IV | 15 | 62 | 4 | LOSO（主） |

[写清划分细节、随机种子数（≥3）、是否用全部 3 session]

### B. Implementation Details
- 优化器、学习率、batch、epoch、早停
- 硬件：RTX 4090
- 代码：录用后公开（**匿名链接**）

### C. Main Results（Tab.1）
| Method | Venue | SEED LOSO | SEED-IV LOSO | Params (M) |
|---|---|---|---|---|
| SVM | — | | | |
| DGCNN [LibEER] | — | | | |
| RGNN [LibEER] | — | | | |
| TSception [LibEER] | — | | | |
| EEG Conformer | TNSRE'23 | | | |
| EmT | TNNLS'25 | | | |
| FreqDGT | MIND'25 | | | |
| **BADG-Former (ours)** | | | | |

> **所有基线数字必须是同协议自复现的**，脚注注明"reproduced by us under identical protocol"。
> 不要混入文献自报值（除 BGAGCN-MT 这类无开源代码的，单独标注）。

### D. Ablation（Tab.2，只做 3 行）
| Variant | SEED LOSO | SEED-IV LOSO |
|---|---|---|
| w/o band-specific graphs（改共享单图） | | |
| w/o graph regularization（去两个正则） | | |
| w/o prototype alignment（纯 ERM） | | |
| **Full model** | | |

### E. Interpretability（Fig.2）
- 学习邻接热力图（映射到 62 导地形）
- 三个定量指标：稀疏度、相邻窗相似度、与情绪脑区重叠率

[Fig.2 占位]

---

## V. Conclusion（0.2 页）

- 一句话总结方法
- 一句话总结结果
- 一句局限 + 未来工作（如：未验证跨数据集迁移）

---

## References（12–15 条，精挑）

1. Zheng & Lu, SEED, IEEE TAMD 2015
2. Zheng et al., EmotionMeter (SEED-IV), IEEE TCyb 2019
3. Wang et al., EEG Conformer, IEEE TNSRE 2023
4. Ding et al., EmT, IEEE TNNLS 2025
5. [BGAGCN-MT], IEEE TAFFC 2024
6. [FreqDGT], IEEE MIND 2025 / arXiv:2506.22807
7. [BF-GCN], IEEE TNNLS 2025
8. [RGNN], IEEE TNNLS 2020
9. [DGCNN], IEEE TNNLS 2018
10. [TSception], IEEE TAFFC 2022
11. [MAT], IEEE TAFFC 2025
12. [LibEER], IEEE TAFFC 2025
13. [EEGain], arXiv:2505.18175
14. [Subject Identity Confounds], Sensors 2026
15. [GDDN], IEEE TAFFC 2024

---

## 写作检查清单

- [ ] 摘要 ≤150 词，数字与正文一致
- [ ] 贡献 3 条与消融 3 行一一对应
- [ ] 所有基线标注是否自复现
- [ ] 协议写清（LOSO / 前 9 后 6 / 是否全 session）
- [ ] 参数量表齐全
- [ ] 无"99%"类虚高数字
- [ ] IEEE 双栏模板、4 页（含参考文献）
- [ ] 图表可读性：字号 ≥8pt，灰度打印能区分

## 写作进度

| 部分 | 状态 |
|---|---|
| Title / Abstract | ☐ |
| Introduction | ☐ |
| Related Work | ☐ |
| Method | ☐ |
| Experiments | ☐ |
| Conclusion | ☐ |
| References | ☐ |

