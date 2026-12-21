# BADG-Former：频段自适应动态图 Transformer 的 EEG 情绪识别

## 当前实验入口 · codex_repair

[AutoDL 与 DeepSeek 执行单](docs/autodl_v3.md) · [冻结协议和 B0–B7 对照表](docs/experiment_protocols.md) · [旧统计更正](docs/evidence/historical_recheck_v3.json)

**正式实验必须保存所有外层预测、每折评估用的模型权重和逐轮日志。** 新入口逐项验收后发布到 [GitHub Releases](https://github.com/Never-forget-national-humiliation/project_for_C/releases)，下载复核后写入回执。仅有汇总、冒烟结果或本地暂存均不可当作完成。原始 EEG 和特征缓存不上传。

先用下面两条命令预览。真实训练只在 AutoDL 执行。旧文档和旧脚本用于追溯，实验流程以 v3 为准。

### 预览命令

    bash code/experiments/run_stage1.sh
    bash code/experiments/run_stage2.sh --seeds all

---

## 1. 目录导航（按"改什么去哪个目录"）

| 目录 | 放什么 | 你会在这里做什么 |
|---|---|---|
| [papers/](papers/) | 方案、论文笔记、写作草稿 | 读论文、写论文 |
| [papers/plan.md](papers/plan.md) | **总方案**（架构/实验/时间线/红线） | 随时回看，改动前先读 |
| [papers/notes/](papers/notes/) | 15 篇必读论文的阅读笔记 | 每读完一篇补一段 |
| [papers/writing/](papers/writing/) | 投稿草稿（EMBC 4 页先写） | 写作与实验并行 |
| [code/src/](code/src/) | **本方法 BADG-Former 的实现** | 自己写代码只放这里 |
| [code/baselines/](code/baselines/) | 5 个第三方基线仓库（只读，不修改原文件） | 跑对比实验 |
| [code/experiments/](code/experiments/) | 实验入口脚本（按协议分） | 写 `run_*.sh` / `run_*.py` |
| [configs/](configs/) | 实验配置文件（yaml） | 改超参、数据路径 |
| [scripts/](scripts/) | 环境配置、克隆、打包脚本 | 开机时跑一次 |
| [docs/](docs/) | 操作手册、数据说明、仓库踩坑记录 | 遇到问题先查这里 |
| [data/](data/) | **只有说明文档**，真实数据不在这里 | 看 [data/README.md](data/README.md) |
| [results/](results/) | 结果表格、图表（不入库） | 跑完实验看这里 |
| [logs/](logs/) | 训练日志（不入库） | 排查报错看这里 |

> **规矩**：第三方仓库一律不改动——要改就复制到 `code/src/` 或 `code/experiments/` 再改。
> 这样升级/重拉基线不会覆盖你的工作，也避免 GPL 代码污染（EEG-Conformer 是 GPL-3.0）。

---

## 2. 数据在哪（重要）

**本地（Windows）**：`E:\AAA_scientific_studies\datas\`
**云端（AutoDL）**：`/root/autodl-tmp/`

详细清单与格式见 [data/README.md](data/README.md)。速览：

| 数据集 | 本地位置 | 大小 | 说明 |
|---|---|---|---|
| SEED 原始预处理 | `datas/SEED/Preprocessed_EEG/` | 7.0 GB | 45 个 `.mat` + `label.mat`，**主数据集** |
| SEED 官方特征 | `datas/SEED/ExtractedFeatures/` | 2.7 GB | SJTU 官方提取的 DE/PSD 等 |
| SEED 扁平特征 | `datas/SEED/Features/` | 1.4 GB | `X_de.npy` (304785×290) 等，**最快能跑** |
| SEED 清洗版 | `datas/SEED/Preprocessed_Clean/` | 6.7 GB | 45 个 `.npz`，58 通道 |
| SEED-IV | `datas/SEED_IV.zip` | 压缩包 | 需解压后确认结构 |
| DEAP | `datas/DEAP/data_python/` | — | 已解压的 Python 版 |

---

## 3. AutoDL 快速开始（明天开机照做）

```bash
# ① 上传并解压代码（本地先跑 scripts/pack_for_upload.sh 生成 zip）
cd /root/autodl-tmp && mkdir -p project_for_C && unzip project_for_C_*.zip -d project_for_C && cd project_for_C

# ② 一键装环境（约 10-15 分钟）
bash scripts/setup_autodl.sh

# ③ 数据放到 /root/autodl-tmp/SEED/Preprocessed_EEG/（见 data/README.md）

# ④ 冒烟测试：验证环境和数据都通了
bash scripts/smoke_test.sh

# ⑤ 跑第一个基线（LibEER 的 DGCNN，SEED 跨被试）
bash code/experiments/run_libeer_dgcnn.sh
```

完整操作手册（选卡、传数据、常见报错）见 [docs/autodl_manual.md](docs/autodl_manual.md)。

---

## 4. 环境（双 conda 环境，已踩过的坑）

| 环境 | Python | torch | 用途 |
|---|---|---|---|
| `eeg_main` | 3.10 | 2.1.x（镜像自带，cu118 或 cu121 均可） | EmT / FreqDGT / EEG-Conformer / ST-DADGAT / 本方法 |
| `eeg_libeer` | 3.9 | 1.13.0+cu117 | **仅 LibEER**（钉死旧版本，不要混装） |

**AutoDL 镜像选**：`PyTorch / 2.1.2 / 3.10(ubuntu22.04) / 11.8`（首选）或 `PyTorch / 2.1.0 / 3.10 / 12.1`。
硬性要求：**torch ≥ 2.0**（4090 是 sm_89）、**Python = 3.10**（不要 3.12）。
原因与冲突细节见 [docs/repo_notes.md](docs/repo_notes.md)、[docs/autodl_manual.md](docs/autodl_manual.md)。

---

## 5. 选卡结论

**RTX 4090 / 4090D（24GB，约 ¥1.88/小时）** —— 本项目模型仅 0.3–3M 参数，显存占用 <4GB，**花钱买的是速度**，总预算约 ¥190–380。

- 4090 售罄时用 **RTX 3090（24GB，约 ¥1.32/小时，包时段更省）**
- **避开**：2080Ti（老驱动跑不了 CUDA 12.1）、4060 8GB、T4、A100 80GB（严重过剩）
- 传数据、解压、克隆仓库用 **无卡模式**（约 ¥0.1/小时）

详见 [docs/autodl_manual.md](docs/autodl_manual.md#2-选卡)。

---

## 6. 文档索引

| 文档 | 用途 |
|---|---|
| [CLAUDE.md](CLAUDE.md) | **云端 Claude 自动读取的工作说明**（规则、环境、数据路径） |
| [TASKS.md](TASKS.md) | **当前待办清单**（从阶段 0 开始执行） |
| [papers/plan.md](papers/plan.md) | 研究总方案（架构、实验、时间线、投稿红线） |
| [docs/autodl_manual.md](docs/autodl_manual.md) | AutoDL 开机到跑通的全流程 |
| [docs/repo_notes.md](docs/repo_notes.md) | 5 个基线仓库的依赖、入口、踩坑清单 |
| [docs/figure_plan.md](docs/figure_plan.md) | **论文实验图清单**（每张图需要保存什么数据） |
| [data/README.md](data/README.md) | 数据清单、格式、云端放置与上传策略 |
| [docs/templates/](docs/templates/) | 实验日志 / 周报模板 |
| [papers/notes/](papers/notes/) | 15 篇论文笔记（已预填调研摘要） |
| [papers/writing/embc4page.md](papers/writing/embc4page.md) | EMBC 4 页草稿框架 |

---

## 7. 当前状态（2026-10-26）

- [x] 研究方案确定（BADG-Former）
- [x] 目录骨架 + 环境脚本 + 文档
- [x] 5 个基线仓库已拉取到 `code/baselines/`
- [x] 数据已就位（本地）
- [ ] 上传代码与数据到 AutoDL
- [ ] 跑通第一个基线
- [ ] BADG-Former 主干实现

