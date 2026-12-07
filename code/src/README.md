# src/ BADG-Former 实现

> 现状：空目录（规划中）。明天开始按下面的文件划分实现。

## 计划文件划分

```
src/
├── data/
│   ├── seed_dataset.py       # SEED/SEED-IV 读取、滑窗、DE 特征
│   └── features.py           # DE / PSD 提取与按试次 z-score
├── models/
│   ├── graph_builder.py      # 三合一邻接：A_pri + A_FC + A_learn
│   ├── gcn.py                # 2 层 GCN/GAT，时间窗共享权重
│   ├── temporal_transformer.py  # 频段共享的时间编码器（Conformer 式）
│   ├── band_fusion.py        # 跨频段门控注意力
│   └── badgformer.py         # 组装
├── losses/
│   ├── supcon.py             # 有监督对比损失
│   ├── prototype.py          # EMA 类原型 + MMD/余弦对齐
│   └── graph_regularizer.py  # L2,1 稀疏 + 拓扑变化速率
└── utils/
    ├── metrics.py            # Acc / Macro-F1 / 每被试结果
    ├── stats.py              # 被试级配对 Wilcoxon + Holm 校正
    └── visualize.py          # 邻接热力图 / 地形图 / 混淆矩阵
```

## 开发顺序（严格按此，防止一次加太多模块调不通）

1. **纯 ERM 主干**：三合一图 + GCN + 共享 Transformer + 频段融合 + CE
   → 目标：SEED LOSO 先跑到 80%+
2. **加图正则**：L2,1 + 变化速率 → 看是否稳定/提升
3. **加泛化损失**：SupCon → 再加原型对齐（分开加，分开记）
4. **消融**：每一步都可单独关闭（用 yaml 开关）

## 代码红线

- 不 import `code/baselines/` 下任何模块
- 不硬编码路径（用 `DATA_ROOT`）
- 所有超参走 `configs/*.yaml`
- 每个 loss 权重可配置，默认 0 表示关闭

