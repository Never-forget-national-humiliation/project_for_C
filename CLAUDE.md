# CLAUDE.md — 云端工作说明

> 本文件会被 Claude Code 在项目根目录启动时**自动读取**。
> 若你是云端实例上的 Claude：先把本文档读完，再动手。

---

## 1. 你在做什么

这是一个 **EEG 情绪识别**研究项目，方法名为 **BADG-Former**（Band-Adaptive Dynamic Graph Transformer），目标是投 **CCF-C 会议**，硬截止 **2027 年 7 月前录用**。

- 研究方案：[papers/plan.md](papers/plan.md)（架构、实验设计、时间线、投稿红线）
- 当前阶段：基建已完成，**准备在 AutoDL 上跑基线实验**
- 关键关卡：**2026-12-15** 检查 SEED LOSO ≥85 且不低于自复现的 EmT/FreqDGT

## 2. 开工前必读（按顺序）

1. [README.md](README.md) —— 目录导航与快速开始
2. [TASKS.md](TASKS.md) —— **你现在的待办清单，从这里开始**
3. [docs/autodl_manual.md](docs/autodl_manual.md) —— 环境、数据、报错处理
4. [docs/repo_notes.md](docs/repo_notes.md) —— 5 个基线仓库的入口与坑（**跑基线前必看**）
5. [papers/plan.md](papers/plan.md) —— 研究方案（改实验设计前必须读）

## 3. 环境

| 环境 | Python | torch | 用途 |
|---|---|---|---|
| `eeg_main`（当前 python） | 3.10 | 2.1.x | EmT / FreqDGT / EEG-Conformer / ST-DADGAT / BADG-Former |
| `eeg_libeer`（conda） | 3.9 | 1.13.0+cu117 | **仅 LibEER** |

```bash
bash scripts/setup_autodl.sh --with-libeer   # 未装环境时先跑这个
bash scripts/smoke_test.sh                   # 验证环境+数据+代码
```

## 4. 数据在哪

数据**不在项目目录里**，在数据盘：

```
/root/autodl-tmp/
├── SEED/Preprocessed_EEG/      # 7 GB，45 个 .mat + label.mat（主数据）
├── SEED/Features/              # 1.4 GB，X_de.npy 等（最快能跑）
├── SEED/ExtractedFeatures/     # 2.7 GB，官方特征
├── SEED_IV/                    # 解压后
└── project_for_C/              # 本项目代码
```

- 所有脚本通过环境变量 **`DATA_ROOT`** 读数据根目录，默认 `/root/autodl-tmp`
- **禁止硬编码绝对路径**
- 数据完整性校验：`ls $DATA_ROOT/SEED/Preprocessed_EEG/*.mat | wc -l` 应为 **49**

## 5. 工作规则（必须遵守）

1. **`code/baselines/` 只读**。要改就复制到 `code/src/` 或 `code/experiments/`。
   - EEG-Conformer 是 **GPL-3.0**，其代码严禁并入 BADG-Former。
2. **所有基线必须同协议自复现**，不允许直接抄论文自报数字（理由见 [papers/notes/11_EEGain.md](papers/notes/11_EEGain.md)）。
   - 例外：BGAGCN-MT 无开源代码，只引用文献数字并标注。
3. **统计检验按被试（n=15）配对** + Holm 校正。
   - **禁止**折级 t 检验（45 折是同一批被试的重复切分，属伪重复）。
4. **每个实验写一条记录**：复制 [docs/templates/experiment_log.md](docs/templates/experiment_log.md) 到 `logs/exp_YYYYMMDD_短名.md`。
5. **结果目录规范**：`results/<数据集>_<协议>/<模型>_seed<种子>_<日期>/`。
6. **每个实验必须落盘论文图表所需产物**（见 [docs/figure_plan.md](docs/figure_plan.md) §5）：
   - 所有实验：`metrics.json`（含 `per_subject`）、`predictions.npy`、`labels.npy`
   - 本方法额外：`features.npy`、`band_gates.npy`、`adjacency.npy`、`ch_names.json`
   - ⚠️ **只存准确率等于白跑**——混淆矩阵、t-SNE、邻接热力图事后无法补出。
7. 报错先查 [docs/autodl_manual.md §8](docs/autodl_manual.md) 与 [docs/repo_notes.md](docs/repo_notes.md)，不要盲目重装环境。
8. **不要改 `papers/plan.md` 的核心决策**（架构、协议、投稿路径），除非用户明确同意。
9. 训练前先确认 GPU：
   ```bash
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
   ```
   无卡模式下 `.cuda()` 会崩，属正常——无卡模式只用于传数据/装环境。

## 6. 常用命令

```bash
# 第一个基线（SEED 跨被试，20-40 分钟）
bash code/experiments/run_libeer_dgcnn.sh

# EmT（首次预处理 1-2 小时）
bash code/experiments/run_emt_seed.sh

# FreqDGT（与本方法最接近，必须对比）
bash code/experiments/run_freqdgt_seed.sh

# EEG-Conformer（5 折）
bash code/experiments/run_conformer_seed.sh

# 只做环境自检
bash scripts/setup_autodl.sh --check
```

## 7. 不要做的事

- ❌ 不要重装/降级镜像自带的 torch（会把其他仓库搞坏）
- ❌ 不要把 LibEER 的依赖装进主环境（torch 1.13 会污染）
- ❌ 不要从仓库根目录直接运行需要子目录入口的脚本（LibEER 要进 `LibEER/`，EmT 要进 `classification/`）
- ❌ 不要删 `/root/autodl-tmp/SEED/` 下的原始数据
- ❌ 不要在无卡模式下跑训练

## 8. 遇到不确定的事

先查文档；文档没有答案时，**记录下问题和已尝试的方案**，不要擅自改研究设计。

## 9. 改代码必须留痕（强制规则）

- 每一轮代码改动都要在 [CHANGELOG.md](CHANGELOG.md) **顶部**新增一条记录，禁止事后美化。
- 每条记录必须包含：改了什么文件/位置、为什么改、依据（代码行号 / 文献 / 数值 / 产物路径）、**未验证的部分**、回滚方式。
- **不知道就写"不知道"或"未验证"**，禁止编造、禁止把推测写成结论。
- 同一轮改动推送到 GitHub 时，提交信息用北京时间 `YYYY-M-D-HH:MM`（例 `2026-12-8-22:07`），
  与 CHANGELOG 条目标题一致，便于 `git log` 双向溯源；Git 引用不能含 `:`，tag 用 `archive-2026-12-8-2207`。
- 实验类改动必须附可复现命令与产物路径，否则视为未验证。

