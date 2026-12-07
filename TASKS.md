# TASKS.md — 当前待办

> 云端 Claude 的**执行清单**。每完成一项就在这里打勾，并写一行结果。
> 最后更新：2026-10-26

---

## 阶段 0：环境就绪（第 1 天）

- [ ] **确认 GPU 可用**
  ```bash
  python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
  ```
  期望：torch 2.1.x + CUDA 11.8/12.1 + RTX 4090

- [ ] **装环境**
  ```bash
  bash scripts/setup_autodl.sh --with-libeer
  ```
  记录：装完时间 ___，有无报错 ___

- [ ] **确认数据已上传**
  ```bash
  ls $DATA_ROOT/SEED/Preprocessed_EEG/*.mat | wc -l    # 应为 49
  ls $DATA_ROOT/SEED/Features/*.npy | wc -l            # 应为 4
  ```

- [ ] **冒烟测试全通**
  ```bash
  bash scripts/smoke_test.sh
  ```
  记录：通过 ___ 项，失败 ___ 项

- [ ] **保存镜像**（AutoDL 控制台 → 保存镜像），记录镜像名：___

---

## 阶段 1：跑通基线（第 1 周）

- [x] **LibEER DGCNN，SEED LOSO**（2026-10-27 完成：15 折，见 results/SEED_LOSO/LibEER-DGCNN_seed2024/）
  ```bash
  bash code/experiments/run_libeer_dgcnn.sh
  ```
  记录：Acc ___%，耗时 ___ 分钟（LibEER 官方参考值 60.87%）

- [ ] **LibEER 其余基线**：RGNN、TSception、EEGNet、SVM
  （同一脚本改模型名；参考 `docs/repo_notes.md` §1）

- [ ] **EmT，SEED LOSO**
  ```bash
  bash code/experiments/run_emt_seed.sh
  ```
  记录：预处理耗时 ___，Acc ___%

- [ ] **FreqDGT，SEED LOSO**
  ```bash
  bash code/experiments/run_freqdgt_seed.sh
  ```
  记录：Acc ___%（**这是 12/15 关卡的关键参照**）

- [ ] **EEG-Conformer，SEED 5 折**
  ```bash
  bash code/experiments/run_conformer_seed.sh
  ```
  记录：Acc ___%

- [ ] 每个实验写一条 `logs/exp_*.md`

---

## 阶段 2：SEED-IV 基线（第 2 周）

- [ ] 解压 SEED-IV 到 `$DATA_ROOT/SEED_IV/`
- [ ] 确认 SEED-IV 数据结构（`eeg_raw_data` / `eeg_feature_smooth`）
- [ ] 用同一批脚本改 `--dataset SEED-IV --num-class 4` 跑基线
- [ ] 记录各模型 SEED-IV LOSO

---

## 阶段 3：BADG-Former 主干（第 3-6 周）

> 严格按顺序，每步都可单独关闭（用 configs 里的开关）

- [ ] **纯 ERM 主干**：三合一邻接 + 2 层 GCN + 频段共享 Transformer + 频段门控融合 + CE
     目标：SEED LOSO ≥80%
- [ ] **加图正则**：L2,1 稀疏 + 拓扑变化速率
- [ ] **加 SupCon**（单独记效果）
- [ ] **加类原型对齐**（单独记效果）
- [ ] **参数量/FLOPS 统计**（对比 EmT、FreqDGT、EEG Conformer）

---

## 阶段 3.5：落盘规范（**跑消融前必须完成**）

> 目的：让每张论文图都有数据可画。清单见 [docs/figure_plan.md](docs/figure_plan.md)。

- [ ] 所有训练脚本加"保存预测"逻辑 → `predictions.npy` / `labels.npy`
- [ ] 所有训练脚本生成 `metrics.json`（含 `per_subject`、混淆矩阵、每类 F1）
- [ ] BADG-Former 加导出钩子：`features.npy`、`band_gates.npy`、`adjacency.npy`、`ch_names.json`
- [ ] 装 `thop` 或 `torchprofile`，统计参数量与 FLOPS
- [ ] 写 `scripts/parse_libeer_log.py`：从 LibEER 日志解析每折 `best_test_acc`
- [ ] 写 `scripts/make_figures.py`：从 `results/**/metrics.json` 出 Fig.2/3/4/8

## 阶段 4：消融与补充实验（12 月）

- [ ] 三合一邻接拆分（先验 / FC / 可学习）
- [ ] 逐频段图 vs 共享单图
- [ ] SupCon × MMD 2×2 四格
- [ ] 两个正则项分别开关
- [ ] 对抗变体对照（DANN）——证明"无对抗更稳"
- [ ] 跨 session（SEED 1+2 → 3）
- [ ] 每被试箱线图 + 混淆矩阵 + 每类 F1
- [ ] 被试级配对 Wilcoxon + Holm 校正

---

## 12/15 go/no-go 检查

- [ ] SEED LOSO ≥ 85%？
- [ ] SEED-IV LOSO ≥ 74%？
- [ ] 不低于自复现的 EmT / FreqDGT 均值？

**全部为是** → 投 IJCNN 2027（1/31 截稿）
**否则** → 12/20 前转 EMBC 4 页版（1/24 截稿）

---

## 待用户确认的问题

- [ ] 数据集名称：用户曾提到 "SEED-VI"，但官方无此数据集（应为 SEED-V 或 SEED-VII）——使用时需确认
- [ ] `Preprocessed_Clean` 是 **58 通道**（比标准 62 通道少 4 个），论文方法节要说明剔除了哪些通道
- [ ] `Processed_trials_for_conformer_npy` **只有 session1**，做不了跨 session 实验

