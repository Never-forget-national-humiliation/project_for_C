# 12 · LibEER: A Comprehensive Benchmark and Algorithm Library for EEG-based Emotion Recognition

## 基本信息

| 项 | 内容 |
|---|---|
| 出处 | IEEE TAFFC 2025, 16(4): 3596–3613（arXiv:2410.09767） |
| DOI | 10.1109/TAFFC.2025.3605833 |
| 代码 | https://github.com/XJTU-EEG/LibEER （**已拉到 `code/baselines/LibEER`**） |
| 本地 PDF | ❌ 需下载 |
| 优先级 | 泛读，但**实验协议直接采用** |
| 状态 | ☐ 未读 |

## 一句话结论

EEG 情绪识别的**协议事实标准 + 17 个基线模型库**，定义了 SEED 系列的多种数据划分（包括前 9 试次训练 / 后 6 试次测试）。

## 对本项目最直接的价值

### 1. 协议定义（写方法节时直接引用）
| setting | 含义 | 用途 |
|---|---|---|
| `seed_sub_dependent_train_val_test_setting` | 主体依赖 train/val/test | 辅表 |
| `seed_sub_independent_train_val_test_setting` | **跨被试 LOSO** | **主表** |
| `seed_sub_dependent_front_back_setting` | **前 9 试次训练 / 后 6 试次测试** | 辅表，文献最常用 |

### 2. 基线模型清单（17 个）
`DGCNN / RGNN / TSception / EEGNet / ACRNN / BiDANN / DCCA / MSMDA / PR-RL / R2GSTNN / HSLT / GCBNet / NSAL-DGAT / CDCN / FBSTCNet / SVM / DBN`

→ 我们的 8 个核心基线里，**6 个可以直接从这里跑**（DGCNN、RGNN、TSception、EEGNet、SVM、Transformer）
→ 只有 EmT、FreqDGT、EEG-Conformer 需要另外跑

### 3. 数据集读取器
支持 SEED / SEED-IV / DEAP / DREAMER / SEED-V / MPED / FACED / MAHNOB-HCI

## 关键数字（官方 README）

| 模型 | SEED 跨被试 LOSO |
|---|---|
| DGCNN | 60.87% |
| RGNN | 57.20% |
| GCBNet | 56.32% |

> ⚠️ 这些数字远低于文献常见的 90%+，**正是因为协议严格**。我们的 LOSO 数字如果要与文献比，必须说明协议差异。

## 复现注意（详见 docs/repo_notes.md）

- **必须 Python 3.9**（torch 1.13 + sklearn 1.4.2 + `from symbol import trailer`）
- requirements.txt 漏 `mne / mat73 / xmltodict / pandas / matplotlib`，必须补装
- 必须在 `LibEER/` 目录内运行
- 18 个 `*_train.py` 入口，参数通用

## 疑问 / 待验证

- [ ] `seed_de_lds` 指的是官方提取的 DE+LDS 特征，还是自己提取的？
- [ ] `-save_data` 缓存机制怎么用（能省多少重复预处理时间）
- [ ] 它的 LOSO 是 leave-one-subject-out 还是 leave-one-trial-out？

## 引用位置

- [x] Experiments（协议定义 + 基线来源）
- [x] Introduction（领域基准缺失的论据）

