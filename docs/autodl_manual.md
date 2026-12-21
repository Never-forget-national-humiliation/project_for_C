# AutoDL 操作手册

> 新的 SEED 训练、归档和复核请使用 [AutoDL v3 执行单](autodl_v3.md)。下文为历史环境说明。

> 从选卡到跑通第一个实验的完整流程。照此执行约需 2–4 小时（不含数据上传时间）。
> 价格与界面以 AutoDL 官网实际为准（2026-10 行情）。

---

## 1. 一页速查

```bash
# ── 本地（Windows）──
bash scripts/pack_for_upload.sh          # 生成 dist/project_for_C_<日期>.zip

# ── AutoDL（无卡模式，传数据）──
cd /root/autodl-tmp && mkdir -p project_for_C && unzip project_for_C_*.zip -d project_for_C && cd project_for_C
# 上传 SEED 数据到 /root/autodl-tmp/SEED/（见 §4）

# ── AutoDL（开卡后）──
bash scripts/setup_autodl.sh              # 装主环境（~10 分钟）
bash scripts/setup_autodl.sh --with-libeer # 装 LibEER 环境（再 ~10 分钟）
bash scripts/smoke_test.sh                # 验证
bash code/experiments/run_libeer_dgcnn.sh # 第一个基线
```

---

## 2. 选卡

### 结论：RTX 4090 / 4090D（24 GB）

本项目模型只有 **0.3–3 M 参数**，输入是 62 通道 × 5 频段的特征，batch 64 下**显存占用 < 4 GB**。
所以**花钱买的不是显存，是速度**——4090 的训练吞吐约是 3090 的 1.5–2 倍，赶 12/15 节点更有优势。

| 卡型 | 显存 | 参考价 | 结论 |
|---|---|---|---|
| **RTX 4090 / 4090D** | 24 GB | ≈ ¥1.88/h（会员 ~¥1.79） | ✅ **首选**，总预算 ≈ ¥190–380 |
| RTX 3090 | 24 GB | ≈ ¥1.32/h（7 天包时段 ~¥1.29） | ✅ 备选；连租多天选包时段可省 ~35% |
| RTX 4060 | 8 GB | 更低 | ⚠️ 显存无余量且慢，不推荐 |
| RTX 2080Ti | 11 GB | 低 | ❌ 老驱动（470 系列）跑不了 CUDA 12.1 镜像 |
| T4 | 16 GB | 低 | ❌ Turing 吞吐差 |
| A100 80GB | 80 GB | ≈ ¥5.98/h | ❌ 对本项目严重过剩 |

**总预算估算**：按 100–200 GPU 小时计，4090 约 **¥190–380**。
**省钱要点**：
- 传数据、解压、装环境用 **无卡模式**（≈ ¥0.1/h）
- 实验跑完立即关机（AutoDL 按小时计费，关机不收 GPU 费但收少量存储费）
- 连续多天跑用 **包时段**（比按量便宜约 35%）

---

## 3. 开机与镜像

1. 登录 AutoDL → **算力市场** → 地区选离你近的（如内蒙、兰州）
2. GPU 选 **RTX 4090**
3. 镜像选择（下拉框四项）：

   | 选项 | 选什么 | 说明 |
   |---|---|---|
   | 框架 | **PyTorch** | 不要选 Miniconda（没预装 torch） |
   | 版本 | **2.1.2**（或 2.1.0） | 必须 ≥2.0 |
   | Python | **3.10(ubuntu22.04)** | 不要 3.12 |
   | CUDA | **11.8**（首选）或 **12.1** | 两者都能跑 |

   → 即 `PyTorch / 2.1.2 / 3.10(ubuntu22.04) / 11.8`

   **为什么**：
   - RTX 4090 是 sm_89，torch 1.12 的预编译只到 sm_86 → **跑不了**
   - Python 3.12 镜像（2.3/2.5/2.7/2.8 系列）老 EEG 依赖兼容性差
   - CUDA 11.8 的 PyG（torch-scatter/torch-sparse）轮子最全，所以首选 11.8
   - LibEER 的 torch 1.13+cu117 在独立 conda 环境里跑，靠驱动向后兼容，不受镜像 CUDA 影响

   ❌ **不要选**：任何 py3.12 镜像、torch 1.12 镜像、Miniconda 镜像
4. **数据盘扩容到 100–150 GB**（SEED 7 GB + SEED-IV 7 GB + EmT 预处理几十 GB，50 GB 会爆）
   - 扩容费用约 ¥0.3–0.7/天
5. 开机

### 目录约定

| 路径 | 用途 | 是否持久 |
|---|---|---|
| `/root/autodl-tmp/` | **数据盘**，放数据、代码、结果 | ✅ 持久（但无冗余，重要文件要备份） |
| `/root/autodl-fs/` | 网盘挂载 | ✅ 更稳，但慢 |
| `/root/`（系统盘） | 镜像自带环境 | ❌ 重置镜像会丢 |

> **代码和结果都放 `/root/autodl-tmp/`**，不要放 `/root/`。

---

## 4. 上传代码与数据

### 4.1 代码（约 3–5 MB）

本地执行：
```bash
bash scripts/pack_for_upload.sh
# 产物：dist/project_for_C_<日期>.zip
```

AutoDL 上传方式（任选）：
- **JupyterLab 网页上传**：左侧文件树 → 上传，适合 < 100 MB
- **scp**（推荐）：
  ```bash
  scp -P <实例端口> dist/project_for_C_*.zip root@<实例地址>:/root/autodl-tmp/
  ```
  实例地址与端口在 AutoDL 控制台「登录指令」里能看到

云端解压：
```bash
cd /root/autodl-tmp && mkdir -p project_for_C && unzip project_for_C_*.zip -d project_for_C && cd project_for_C
```

### 4.2 数据（重点：别一次传 25 GB）

按优先级分批传，**先传 1.4 GB 的扁平特征**把流程跑通，再传 7 GB 原始数据。

| 优先级 | 本地路径 | 云端目标 | 大小 |
|---|---|---|---|
| **P0** | `datas/SEED/Features/` | `/root/autodl-tmp/SEED/Features/` | 1.4 GB |
| **P1** | `datas/SEED/Preprocessed_EEG/` | `/root/autodl-tmp/SEED/Preprocessed_EEG/` | 7.0 GB |
| P2 | `datas/SEED/ExtractedFeatures/` | `/root/autodl-tmp/SEED/ExtractedFeatures/` | 2.7 GB |
| P3 | `datas/SEED_IV.zip` | `/root/autodl-tmp/`（云端解压） | 6.9 GB |
| P4 | `datas/SEED/Preprocessed_Clean/` | `/root/autodl-tmp/SEED/Preprocessed_Clean/` | 6.7 GB |

**传输建议**：
1. ⚠️ **压缩没用**：SEED 的 `.mat` 本身已是压缩格式，实测 `gzip -6` 后仍有 **99%**，不要浪费时间压缩。
2. **网络不稳/带宽低时用分块续传脚本**（本项目自带，断线自动跳过已传块）：
   ```bash
   SSH_HOST=root@connect.nmb1.seetacloud.com SSH_PORT=28612 \
   bash scripts/resume_upload.sh \
     "E:/AAA_scientific_studies/datas/SEED/Preprocessed_EEG" \
     /root/autodl-tmp/SEED 20M
   ```
   - 需要先配置好 SSH 认证（密钥或 `SSH_ASKPASS`）
   - 重跑同一条命令即可续传
   - 每块 20 MB，网络断一次最多损失一块
3. 若有可用密钥，`rsync -avP --partial` 也很快（Windows 需额外安装）。
4. 无卡模式下传最省钱（≈ ¥0.1/h）。
5. 传完校验：
   ```bash
   ls /root/autodl-tmp/SEED/Preprocessed_EEG/*.mat | wc -l   # 应为 49
   ```

**实测带宽参考**（2026-10-26，家庭宽带上行）：
| 数据 | 大小 | 实测耗时 |
|---|---|---|
| 10 MB 测试块 | 10 MB | 71 秒（≈141 KB/s） |
| Features 全集 | 1.4 GB | ≈2.7 小时 |
| Preprocessed_EEG | 7.0 GB | **≈14 小时** |

→ 7 GB 建议**挂夜间续传**（`nohup` + 本脚本），或只传部分被试先跑通流程。

**替代方案**：若上行带宽是瓶颈，可考虑先把数据放到国内云盘/对象存储，再在 AutoDL 上高速下载（无需翻墙）。

---

## 5. 装环境

```bash
cd /root/autodl-tmp/project_for_C
bash scripts/setup_autodl.sh               # 主环境（镜像自带 python）
bash scripts/setup_autodl.sh --with-libeer # LibEER 隔离环境（可选，约 10 分钟）
```

- 主环境直接用镜像自带 python（已带 torch 2.1 + CUDA），不重复下载 torch
- LibEER 需要 Python 3.9 + torch 1.13，单独建 `eeg_libeer` conda 环境
- 全程用清华 pip 源

**装完建议保存镜像**：AutoDL 控制台 →「保存镜像」，下次换卡/续租直接复用，省 20 分钟。

---

## 6. 验证

```bash
bash scripts/smoke_test.sh
```

检查 5 项：Python 依赖 / SEED 原始数据 / 扁平特征 / 5 个基线仓库 / 单 trial 解析。
全通过后即可跑实验。**这一步不训练模型，只验证连通性。**

---

## 7. 跑第一个实验

```bash
bash code/experiments/run_libeer_dgcnn.sh
```

预期：
- 首次会做预处理，20–40 分钟（4090）
- 日志在 `logs/libeer/`
- 结果应落在 **SEED 跨被试 LOSO 约 55–65%** 区间（LibEER 官方 README 的 DGCNN 是 60.87%）

> 这个数字看起来低是**正常的**——SEED 跨被试本来就难，文献里 55–93% 的巨大波动正是我们方案要解决的问题之一。
> **不要**拿它和 subject-dependent 的 90%+ 比。

跑通后再依次：
```bash
bash code/experiments/run_emt_seed.sh       # EmT（首次预处理 1-2 小时）
bash code/experiments/run_freqdgt_seed.sh   # FreqDGT（与本方法最接近）
bash code/experiments/run_conformer_seed.sh # EEG-Conformer（5 折）
```

---

## 8. 常见报错

| 报错 | 原因 | 解决 |
|---|---|---|
| `ModuleNotFoundError: No module named 'config'` | 在仓库根目录运行了需要子目录入口的脚本 | `cd LibEER` 或 `cd EmT/classification` 后再跑 |
| `FileNotFoundError: ... .mat` | 数据路径不对 | 确认 `DATA_ROOT` 且数据已上传；脚本用 `$DATA_ROOT` 而非硬编码 |
| `ImportError: cannot import name 'trailer' from 'symbol'` | Python 3.10+ 跑了 LibEER | 激活 `eeg_libeer`（Python 3.9），或删掉 `load_data.py` 第 4 行 |
| `AssertionError: Torch not compiled with CUDA enabled` | 装成了 CPU 版 torch | 用镜像自带 torch，或按镜像对应的 CUDA 源重装（cu118/cu121） |
| `charset_normalizer` ImportError（EmT） | 缺 chardet | `pip install chardet` |
| `einsum subscripts must be a string`（Conformer） | einops 版本旧 | `pip install --upgrade einops` |
| `CUDA out of memory` | batch 太大 | 本项目正常不会出现；把 batch 减半即可 |
| `No space left on device` | 数据盘满 | 扩容，或 `rm -rf work/*/data_processed` 清缓存 |
| 训练卡住不动 | 数据处理单线程 | 正常，EmT 首次预处理就是很慢；看日志确认在推进 |
| 无卡模式下 `.cuda()` 报错 | 无卡模式没有 GPU | 正常，无卡模式只用于传数据/装环境 |
| `git push` 报 `Error in the HTTP2 framing layer` / `GnuTLS recv error (-110)` / 443 超时 | 直连 GitHub 不通 | 先 `source /etc/network_turbo`（或 `export http_proxy=http://172.26.1.26:12798 https_proxy=$http_proxy`），再 `git -c http.version=HTTP/1.1 push origin main`；代理只对当前 shell 生效 |

---

## 9. 成本控制

| 操作 | 建议 |
|---|---|
| 传数据、装环境、调试小脚本 | **无卡模式**（≈ ¥0.1/h） |
| 正式训练 | 开 4090，跑完立即关机 |
| 多天连续实验 | 包时段（约省 35%） |
| 换卡/续租 | 先「保存镜像」，避免重装 |
| 数据盘 | 100–150 GB 足够；跑完清理中间产物 |

**预估总花费**：¥200–500（含试错）。

---

## 10. 结果回传与备份

数据盘**无冗余**，重要结果要备份：

```bash
# 云端打包结果
cd /root/autodl-tmp/project_for_C
tar -czf results_$(date +%Y%m%d).tar.gz results/ logs/

# 本地拉回
scp -P <端口> root@<地址>:/root/autodl-tmp/project_for_C/results_*.tar.gz ./results/
```

或挂载 AutoDL 网盘 `/root/autodl-fs/` 定期同步。

**命名规范**（避免三个月后找不到文件）：
```
results/<数据集>_<协议>/<模型>_<seed>_<日期>/
例：results/SEED_LOSO/BADGFormer_seed2024_20261215/
```

---

## 11. 明天的最短路径（按顺序勾选）

- [ ] 本地 `bash scripts/pack_for_upload.sh` 生成 zip
- [ ] AutoDL 选 4090 + PyTorch 2.1.2/py3.10/cu118 + 数据盘 100 GB，**无卡模式**开机
- [ ] 上传 zip 与 `SEED/Features/`（1.4 GB）
- [ ] 解压、`bash scripts/setup_autodl.sh`
- [ ] 上传 `SEED/Preprocessed_EEG/`（7 GB，可与装环境并行）
- [ ] `bash scripts/smoke_test.sh` 全通
- [ ] 关机 → 开卡（4090）→ `bash code/experiments/run_libeer_dgcnn.sh`
- [ ] 保存镜像（省下次 20 分钟）
- [ ] 跑完关机，结果打包拉回本地

