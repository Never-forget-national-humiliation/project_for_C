# 基线仓库笔记（依赖 / 入口 / 踩坑）

> 5 个仓库已拉取到 `code/baselines/`，均**已删除自带 `.git`**，属于本项目文件树的一部分。
> 最后核实：2026-10-26。仓库若有更新，以实际代码为准。

---

## 0. 速查表

| 仓库 | 环境 | 真实入口 | 必需数据 | 能否直接跑通 | 许可证 |
|---|---|---|---|---|---|
| LibEER | `eeg_libeer` (py3.9 / torch1.13) | `LibEER/*_train.py` | SEED `.mat` 或官方特征 | ✅ 可 | MIT |
| EmT | `eeg_main` (py3.10 / torch2.1) | `classification/main-SEED.py` | SEED `Preprocessed_EEG` | ✅ 改路径后可 | CBCR 1.0（禁商用） |
| FreqDGT | `eeg_main` | `main.py`（**不是** README 写的 train_freqdgt.py） | SEED `Preprocessed_EEG` | ⚠️ 需传两个路径参数 | MIT（无 LICENSE 文件） |
| EEG-Conformer | `eeg_main` | `conformer_seed_1s_5fold.py` | 预处理后的 `.npy` | ✅ 已有本机改造版 | **GPL-3.0** |
| ST-DADGAT | `eeg_main` | **无训练脚本，需自己写** | 自备 `(N, 62, 5)` DE 特征 | ❌ 只能当模型定义用 | 无（All Rights Reserved） |

---

## 1. LibEER（XJTU-EEG/LibEER）

**定位**：SEED 系列**协议事实标准** + 17 个基线模型库。论文已正式发表于 IEEE TAFFC 2025。

### 环境（必须独立环境，勿混装）
```
Python 3.9（硬约束）
torch==1.13.0+cu117
torchvision==0.14.1  torchaudio==0.13.1
torch_geometric==2.4.0
numpy==1.24.3  scikit-learn==1.4.2  scipy==1.9.3  tqdm==4.66.4  PyYAML==6.0.1
```

**Python 3.9 是唯一解**，三个约束同时成立：
1. torch 1.13 只支持 Python ≤ 3.10
2. sklearn 1.4.2 要求 Python ≥ 3.9
3. `LibEER/data_utils/load_data.py` 第 4 行有遗留 `from symbol import trailer`，`symbol` 模块在 Python 3.10 已被移除 → 3.10+ 直接 ImportError

> 备选：删掉那行无用导入后可用 3.10，但独立环境选 3.9 最稳。

### ⚠️ requirements.txt 有遗漏
只装 `requirements.txt` 会在 `import load_data` 时崩，必须补装：
```
mne  mat73  xmltodict  pandas  matplotlib
```
（`braindecode` / `skorch` 仅在去伪迹代码里用到，按需安装）

### 运行
```bash
cd code/baselines/LibEER/LibEER   # ⚠️ 入口在嵌套子目录，models/ config/ data_utils/ 都在这一层
python DGCNN_train.py \
  -metrics 'acc' 'macro-f1' -metric_choose 'macro-f1' \
  -setting seed_sub_independent_leave_one_out_setting \
  -dataset_path $DATA_ROOT/SEED \
  -dataset seed_raw -feature_type de_lds \
  -batch_size 32 -seed 2024 -epochs 80 -onehot
```

### ⚠️ 数据参数语义（极易踩坑，2026-10-27 实测定论）

| `-dataset` | `dataset_path` 应为 | 实际读取 |
|---|---|---|
| `seed_raw` | **SEED 根目录** | `$dataset_path/Preprocessed_EEG/*.mat`，自行计算 DE+LDS |
| `seed_de_lds` | **SEED 根目录** | `$dataset_path/ExtractedFeatures/*.mat`（官方特征，需另外下载 2.7 GB） |

- 源码里 `read_seed_raw()` 会自己 `dir_path += "/Preprocessed_EEG"`，`read_seed_feature()` 会 `dir_path += "/ExtractedFeatures"`
- **把路径写成 `.../Preprocessed_EEG` 会变成 `.../Preprocessed_EEG/Preprocessed_EEG`**，报 `FileNotFoundError`
- 只有 `Preprocessed_EEG` 时用 `seed_raw`；有官方特征时才用 `seed_de_lds`

### 协议参数 `-setting`（见 `docs/PresetSetting.md`）

| setting | 含义 | 用途 |
|---|---|---|
| `seed_sub_independent_leave_one_out_setting` | **真 LOSO**：15 折，每折留 1 被试 | **主表** |
| `seed_sub_independent_train_val_test_setting` | 随机 9 训练 / 3 验证 / 3 测试 | ⚠️ **不是 LOSO**，别当主表 |
| `seed_sub_dependent_front_back_setting` | 前 9 试次训练 / 后 6 测试 | 辅表 |
| `seed_sub_dependent_train_val_test_setting` | 主体依赖 train/val/test | 辅表 |

> LOSO 预设默认只加载 **session 1**（`sessions=[1]`）；要全 3 个 session 需显式传 `-sessions 1 2 3`，数字会与 LibEER README 不可比。

### ⚠️ 隐藏依赖（requirements.txt 里没有，但导入就会崩）

`models/Models.py` 一次性导入**所有**模型，其中 `FBSTCNet` 依赖：
`torchaudio` `skorch` `braindecode` `tabulate` `docstring_inheritance` `torchinfo` `einops`

→ 即使只跑 DGCNN，缺任何一个都会报 `ModuleNotFoundError`。
→ `braindecode` 必须 `--no-deps` 安装（否则 pip 会把 torch 升到 2.x）。
→ `torch` 用 **1.13.0**、`torchaudio` 用 **0.13.0**；`0.13.1`/`torchvision 0.14.1` 对应 torch 1.13.1，会解析冲突。

### ⚠️ 上游 bug 补丁（必需，否则跑不起来）

`DGCNN_train.py`、`RGNN_train.py` 等多个入口都会传 `test_sub_label`，
但 `Trainer/training.py` 的 `train()` 签名里没有这个参数 → `TypeError`。

已在本仓库做最小补丁（`Trainer/training.py`）：在签名末尾加 `test_sub_label=None`，接收但不使用。
重新拉取上游代码时**必须重新打这个补丁**。

同类补丁还有两处（2026-10-27）：
1. `Trainer/graphTraining.py` 的 `train()` 同样加 `test_sub_label=None`（否则 RGNN 崩溃）
2. `svm_train.py` 第 43 行：LOSO 下验证集为空，`np.argmax(val_label, axis=1)` 会报 `AxisError`，
   已改为空数组时跳过

### ⚠️ TSception / EEGNet 暂不可用（上游 bug）

这两个模型需要**原始时间序列**（200 个时间点），不能吃 DE 特征（5 维）。
加 `-only_seg` 走原始分段路径时，`data_utils/preprocess.py:332` 的
`segment_data()` 仍按特征格式取维度，直接 `IndexError`。
→ 属于上游 `only_seg` 分支未适配 raw 数据，**当前先跳过这两个基线**；
   核心基线用 DGCNN / RGNN / SVM / EEG Conformer / EmT / FreqDGT 即可。

### ⚠️ conda 激活陷阱

`source "$(conda info --base)/etc/profile.d/conda.sh"` 在本机会因 `conda info` 输出混入
`RequestsDependencyWarning` 而得到被污染的路径，导致 `conda activate` **静默失败**（仍在 base 环境）。
→ 直接写死：`source /root/miniconda3/etc/profile.d/conda.sh`。
- **18 个训练入口**：`DGCNN_train.py`、`RGNN_train.py`、`TSception_train.py`、`EEGNet_train.py`、`ACRNN_train.py`、`BiDANN_train.py`、`svm_train.py` 等，参数通用
- 只有 **RGNN 系列**需要 PyG（DGCNN 等是纯 torch 实现）
- 单卡训练，`-device` 只支持 `cuda` / `cpu`
- 预处理结果缓存到 `-data_dir`（默认 `./data_processed`），可反复复用

---

## 2. EmT（yi-ding-cs/EmT）

**定位**：图 + Transformer 跨被试 SOTA，本方法的架构同族基线。

### 环境
- **仓库无 requirements.txt / environment.yml**
- Python 3.8–3.10 均可（主环境 `eeg_main` 即可）
- torch 1.13 或 2.x 都行；**必须 CUDA 版**（`count_acc` 里无条件 `torch.cuda.FloatTensor`）
- **不需要 PyG**——GCN 是纯 PyTorch 手写（邻接矩阵为 `nn.Parameter`），这是它复现友好的优点
- 依赖：`torch einops numpy scipy scikit-learn pandas h5py tqdm`
- ⚠️ **`chardet` 必须装**（否则 `charset_normalizer` ImportError）

### 运行
```bash
cd code/baselines/EmT/classification    # ⚠️ 必须在 classification/ 内运行
python main-SEED.py --data-path $DATA_ROOT/SEED/Preprocessed_EEG
```

### ⚠️ 必改的硬编码路径
| 文件 | 默认值 |
|---|---|
| `main-SEED.py` | `D:\DingYi\Dataset\SEED\SEED\Preprocessed_EEED` |
| `main-FACED.py` | `D:\DingYi\Dataset\FACED` |
| `main-THU-EP.py` | `D:\DingYi\Dataset\THU` |
| `regression/configs.py` | `D:\DingYi\Dataset\MAHNOB-O\...` |

- `ROOT = os.getcwd()`，预处理 pkl 与 save 目录都挂在当前工作目录下 → **必须在 `classification/` 内运行**
- 首次运行会做**全量预处理**（7 频段 Chebyshev 滤波 → 20s 滑窗 → 2s 子窗 → rPSD），CPU 密集、内存 16–32 GB，耗时较长
- 预处理产物路径：`data_processed/data_{格式}_{数据集}_{标签类型}/subN.pkl`

### 注意
- 只用于**分类**（SEED / FACED / THU-EP）；回归（MAHNOB）缺骨干权重和连续标签，本项目用不到，别碰
- 许可证 CBCR 1.0：**禁止商用**，学术投稿无碍

---

## 3. FreqDGT（NZWANG/FreqDGT）

**定位**：与 BADG-Former 最接近的已发表工作（频带自适应 + 动态图 + Transformer），**必须精读、必须对比**。

### 环境
- 无 requirements.txt；依赖 `torch numpy scipy scikit-learn einops`
- ⚠️ README **漏列** `tqdm` 和 `h5py`，要手动装

### 运行
```bash
cd code/baselines/FreqDGT
python main.py \
  --data-path $DATA_ROOT/SEED/Preprocessed_EEG \
  --processed-data-path code/baselines/FreqDGT/data_processed/data_rPSD_SEED_NA \
  --num-class 3 --session-to-load 1 2 3
```

### ⚠️ 三个坑
1. **README 里的 `train_freqdgt.py` 不存在**，真实入口是 `main.py`
2. `--processed-data-path` 的默认值与预处理实际输出目录**不一致**，不显式传必 `FileNotFoundError`
3. `--log-path` / `--results-path` 默认写到 `/root/autodl-tmp/EEG-Lipschitz/par`（**其他项目的残留路径**），必须覆盖
4. `--run-twice` 默认 `True`，会跑两遍 LOSO（2×15 被试）→ 想省一半算力需改 `main.py` 源码
5. `--feature-type DE` 是死代码（argparse 只有 rPSD 选项）；FACED 加载器未实现

---

## 4. EEG-Conformer

**定位**：标准时间 Transformer 编码模板 + 必比基线。

### 特殊说明
`code/baselines/EEG-Conformer/` 是**从本机 `codes/conformer_seed/EEG-Conformer-main` 复制的已改造版**，包含：
- 原仓库文件（`conformer.py`、`preprocessing/`、`visualization/`）
- 用户自己写的 `conformer_seed_1s_5fold.py`（1 秒分段 5 折，报告 95.30%）
- `convert_mat_to_npy.py`（`.mat` → `.npy`）

**没有重新下载原仓库**，因为改造版更有价值。

### 运行
```bash
cd code/baselines/EEG-Conformer
python conformer_seed_1s_5fold.py     # 需先把 SEED 切成 1 秒段
```

### ⚠️ 坑
- 原 README 要求 torch 1.12：**1.12 预编译最高只到 sm_86，RTX 4090 上跑不了** → 用主环境 torch 2.1
- 报 `einsum subscripts must be a string` 时：`pip install --upgrade einops`
- SEED 标签需 `label - 1` 转成 0 索引
- 新版 v7.3 `.mat` 要用 `h5py` 读
- 脚本顶部 `data_path` 硬编码为 Windows 路径，需改成 `$DATA_ROOT`
- 🔴 **许可证 GPL-3.0（copyleft）**：BADG-Former 的代码**严禁**复制进该目录或反向合并其代码，否则整个项目被迫 GPL

---

## 5. ST-DADGAT（cvmdsp/ST-DADGAT）

**定位**：动态 GAT + 域适应基线。**只有模型定义，没有训练脚本。**

### 环境
`torch 2.x` + `pandas numpy scipy` + ⚠️ **`openpyxl`**（读通道坐标 xlsx 必需）

### ⚠️ 复现成本高，提前评估
| 缺什么 | 影响 |
|---|---|
| 训练脚本 | 数据加载、训练循环全要自己写 |
| MMD 域适应损失 | 核心模块缺失，需按论文自行实现 |
| LOSO 协议 | 需自己搭 |
| 通道坐标文件 | 第 8 行硬编码 `C:/Users/hbu/Desktop/seed_channel.xlsx`，需自备 62 导 3D 坐标 |

→ **文献里 84.68% / 74.97% 无法直接复跑**。时间紧时降级为"文献数字 + 讨论"，不强行复现。

### 其他
- 输入是自备的 `(batch, 62, 5)` 五频段 DE 特征
- 默认输出 4 类（SEED-IV 设定），跑 SEED 需改 `fc3` 输出维度为 3
- 无 LICENSE（默认 All Rights Reserved），**引用即可，勿再分发**

---

## 6. 通用踩坑清单

| 坑 | 后果 | 处理 |
|---|---|---|
| 从仓库根目录运行需要子目录入口的脚本 | `ModuleNotFoundError` | LibEER 进 `LibEER/`，EmT 进 `classification/` |
| 无卡模式跑训练 | EmT/FreqDGT/ST-DADGAT 硬编码 `.cuda()` 直接崩 | 无卡模式只用于传数据、解压、clone |
| Linux 下沿用 Windows 路径 | `FileNotFoundError` | 全部改 `$DATA_ROOT`（默认 `/root/autodl-tmp`） |
| 直接 `pip install -r requirements.txt` | LibEER 缺 mne 等，EmT/FreqDGT 根本没 requirements | 按 `scripts/setup_autodl.sh` 的清单装 |
| 把 LibEER 的 torch 1.13 装进主环境 | 其他仓库全部降级 | 双环境隔离 |
| 数据盘只有 50 GB | SEED 7 GB + SEED-IV 7 GB + EmT 预处理几十 GB 会爆 | 扩到 100–150 GB，或边跑边清 |

---

## 7. 许可证对照（投稿与开源时注意）

| 仓库 | 许可证 | 对本项目的影响 |
|---|---|---|
| LibEER | MIT | 可自由使用 |
| EmT | CBCR License 1.0 | 学术可用，禁商用 |
| FreqDGT | README 称 MIT，仓库无 LICENSE 文件 | 引用并注明 |
| EEG-Conformer | **GPL-3.0** | **代码隔离，不合并** |
| ST-DADGAT | 无（All Rights Reserved） | 只引用，不分发 |

> 论文中如开源代码，建议新代码独立仓库、MIT 许可，仅通过脚本调用基线，不复制其源码。

