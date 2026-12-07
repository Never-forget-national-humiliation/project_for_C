# code/ 代码目录

```
code/
├── src/              # 本方法 BADG-Former（自己写的代码只放这里）
│   ├── models/       # 图构建、GCN、Transformer、融合
│   ├── data/         # 数据集与特征加载
│   ├── losses/       # SupCon、原型对齐、图正则
│   └── utils/        # 指标、日志、可视化
├── baselines/        # 5 个第三方仓库（只读！不改原文件）
└── experiments/      # 实验入口脚本（bash / python）
```

## 规则

1. **baselines/ 只读**：需要改就复制到 `src/` 或 `experiments/` 再改。
   - 原因①：重拉/升级基线不会覆盖你的工作
   - 原因②：EEG-Conformer 是 GPL-3.0，代码必须隔离
2. **src/ 只放本方法**：不要混入基线代码，否则开源时说不清许可
3. **experiments/ 只放入口**：不写模型定义，只做参数组装与调用

## 实验入口

| 脚本 | 作用 | 预计耗时 |
|---|---|---|
| [run_libeer_dgcnn.sh](experiments/run_libeer_dgcnn.sh) | LibEER DGCNN，SEED LOSO | 20–40 min |
| [run_emt_seed.sh](experiments/run_emt_seed.sh) | EmT，SEED LOSO | 首次预处理 1–2 h |
| [run_freqdgt_seed.sh](experiments/run_freqdgt_seed.sh) | FreqDGT，SEED LOSO | 1–3 h |
| [run_conformer_seed.sh](experiments/run_conformer_seed.sh) | EEG-Conformer，SEED 5 折 | 30–60 min |

## 数据路径约定

所有脚本读环境变量 `DATA_ROOT`：

```bash
export DATA_ROOT=/root/autodl-tmp        # AutoDL
export DATA_ROOT=E:/AAA_scientific_studies/datas   # 本地 Windows
```

**禁止硬编码绝对路径**。

