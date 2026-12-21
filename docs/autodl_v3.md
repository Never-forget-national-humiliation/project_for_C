# 给 AutoDL 和 DeepSeek 的执行单

只在租用机器上跑真实 EEG。先看 [协议和对照表](experiment_protocols.md)。本目录的正式入口是 `scripts/run_controls.py`。两个 `run_stage*.sh` 是它的快捷方式。历史 sweep、seg 和旧 patch 不再作为论文入口。

## 1. 安全同步代码

已有 AutoDL 仓库时先进入项目。以下第一组命令只检查状态和读取远端信息。

```bash
cd /root/code/project_for_C
git status --short --branch
git remote get-url origin
git fetch origin codex_repair
```

远端应是 `Never-forget-national-humiliation/project_for_C`。工作区干净再执行下面三条。`switch` 切换本地分支，`pull --ff-only` 只允许快进更新，`rev-parse` 显示本次实验应记录的完整代码编号。若有未提交文件或分叉，保留原目录，在新的空路径克隆，避免丢失 AutoDL 上的结果。不要用 `reset --hard` 或 `git clean`。

```bash
git switch codex_repair
git pull --ff-only origin codex_repair
git rev-parse HEAD
```

没有克隆过，或者旧目录中存在其他人的修改时，改用下面这组，在新目录继续。已有的 `code/baselines` 被 Git 忽略，需用环境变量指向旧目录中的原始模型。

```bash
git clone --single-branch --branch codex_repair https://github.com/Never-forget-national-humiliation/project_for_C.git /root/code/project_for_C_v3
cd /root/code/project_for_C_v3
git rev-parse HEAD
```

## 2. 先检查环境和数据

```bash
conda activate eeg_main
export DATA_ROOT=/root/autodl-tmp
unset SEED_CACHE
python -c "import torch, numpy, scipy, sklearn; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python scripts/dataset_audit.py --headers-only
python scripts/dataset_audit.py --build
python scripts/test_protocol_v3.py
bash code/experiments/run_stage1.sh
bash code/experiments/run_stage2.sh --seeds all
```

项目默认 Python 3.10、PyTorch 2.1 和已有的 `requirements-main.txt` 环境。先确认能看到显卡。`DATA_ROOT` 下应有 `SEED/Preprocessed_EEG/label.mat` 和 45 个原始 MAT。首轮只生成一次 `SEED/cache/seed_de_1s_v3.npz`，旧缓存不动。已存在但损坏的同名缓存应先另存后重建。核对 `results/_audit/seed_v3.json` 中的 675、152730、185 和 265。仅检查文件头时的索引摘要应为 `dc42795bac957f4ef7b42ca9b2ab8163c310dac5985f3ec076095cc507149c8f`。最后两条只列计划。没有 `--execute` 不训练。

工程测试用随机合成张量。可在 AutoDL 上再用真实管线跑一折一轮冒烟。冒烟固定写入 `results/_smoke/`，不得上传为正式结果。

```bash
bash code/experiments/run_stage2.sh --execute --smoke --variants B0,B2,B7
```

## 3. 先决定归档位置

仓库及 Releases **公开可见**。每个正式实验单独发布一个预发布版本，文件名为 `evidence.zip`，标题带北京时间、模型、视图和种子，标签绑定训练时的 Git 提交。发布前确认允许公开匿名试次编号、标签、预测、模型参数和训练日志。程序使用文件白名单，不会把 EEG、DE 缓存、特征张量、整个工作目录或环境变量表打包。日志仍应检查有无第三方包打印的私有信息。请勿把令牌发给聊天助手、写进命令行参数或提交进仓库。

**建议租用服务器先用暂存模式**。给执行命令加 `--stage-only`，不需要在租用机登录 GitHub。运行状态为 `PENDING GITHUB UPLOAD`。关机或退租前完整下载 `results/SEED_v3/first/` 到可信电脑，保留内部目录树和二进制原文件。之后在装有相同项目代码和 Python 科学计算依赖的可信电脑上执行第 5 节。暂存不会自动转为完成。

如果已经在可信的训练环境配置了 GitHub CLI 和仓库写权限，可去掉下列正式命令的 `--stage-only`。程序会先检查登录和推送权限。每次训练后创建 Release，重新下载、验证，再运行下一个。传输失败会退出，重跑同一条命令时先验证已有的本地包，不会只看 `metrics.json` 跳过。

## 4. 分阶段运行

先跑诊断，固定 2024。此时只做排查，不因某个分数最高就选模型或改参数。

```bash
bash code/experiments/run_stage1.sh --execute --stage-only
python scripts/run_controls.py temporal --execute --stage-only
```

检查 `Duration`、`B2` 和 `B7` 三种输入的差异。查看 R2/R3 的 `epochs.jsonl` 里 `first_batch` 的各项损失、图参数梯度，并核对预测和概率。异常时先保留报告和失败目录。第二阶段先跑一个种子，确认没有缺折、NaN、数据或显存问题后扩到五种子。

```bash
bash code/experiments/run_stage2.sh --execute --stage-only --seeds 2024
bash code/experiments/run_stage2.sh --execute --stage-only --seeds 2024,2025,2026
bash code/experiments/run_stage2.sh --execute --stage-only --seeds all
```

第二阶段含 9 种配置、5 个种子，共 45 个运行。已验证的相同 B2/B7 固定窗结果会复用。可以用 `--variants B0,B1,B2` 分批执行。单次运行是一个完整种子的所有折，断点复用粒度为完整运行。中断的半成品不会自动覆盖。先将该失败子目录移动到批次外单独保存再重试，或用新的 `--batch-id retry1`。不要混用不同代码提交或缓存。默认输出 `results/SEED_v3/first/`，有持久盘时可给每次调用传相同的 `--output-root /root/autodl-tmp/paper_runs`。

同协议 LibEER 参考单列。`LIBEER_ROOT` 直接指向含 `models/RGNN_official.py`、`models/DGCNN.py` 和 `config/model_param/DGCNN.yaml` 的目录。需要 PyYAML、tqdm 和 torch-geometric，已用 PyG 2.5.3 做过合成验证。如果缺上游代码，可以另行克隆 [LibEER](https://github.com/XJTU-EEG/LibEER) 到 `code/baselines/LibEER`。别套用旧训练补丁。

```bash
export LIBEER_ROOT=/root/code/project_for_C/code/baselines/LibEER/LibEER
TEST_LIBEER=1 python scripts/test_protocol_v3.py
python scripts/run_controls.py libeer --execute --smoke
python scripts/run_controls.py libeer --execute --stage-only --seeds all
```

联合留出每种配置每个种子 75 折，预算独立安排。三场次为补充实验。

```bash
python scripts/run_controls.py joint --execute --stage-only --seeds 2024
python scripts/run_controls.py controls --execute --stage-only --sessions 1,2,3 --seeds 2024
```

## 5. 在可信电脑上传和复核

Git 管理源码提交。GitHub CLI 的 `gh` 管理实验 Release，登录 Git 不代表已登录 `gh`。先按 [GitHub CLI 安装说明](https://cli.github.com/) 安装，再在仓库根目录运行。选择 GitHub.com 和浏览器登录，由本人完成授权。命令示例按下载到项目内原路径编写，外置盘可直接改成实际绝对路径。

```bash
gh auth login --hostname github.com --web
gh auth status
python scripts/archive_experiment.py publish-all results/SEED_v3/first
python scripts/analyze_controls.py results/SEED_v3/first --seeds 1 --remote
python scripts/analyze_controls.py results/SEED_v3/first --seeds 5
```

单种子汇总要求 9 个主对照齐全，五种子要求 45 个齐全，后者会逐个重新下载验证。单独汇总 LibEER 时加 `--mode libeer`，联合留出加 `--mode joint`，三场次加 `--sessions 1,2,3`。未跑齐时保留单次报告，禁止伪造缺项。GitHub 发布使用 [创建预发布](https://cli.github.com/manual/gh_release_create)、[上传附件](https://cli.github.com/manual/gh_release_upload)和[下载核对](https://cli.github.com/manual/gh_release_download)。同名已存在时不会覆盖。

独立复查时打开 [Releases](https://github.com/Never-forget-national-humiliation/project_for_C/releases)，复制对应的 `seed-v3-…` 标签，替换下面的 `TAG`。只读核验不执行权重文件。历史扫描检查指定目录中是否达到新归档要求，不推断其他目录中是否另有备份。

```bash
python scripts/archive_experiment.py review TAG
python scripts/archive_experiment.py historical results/SEED_LOSO
python scripts/analyze_codex_repair_results.py --summary docs/evidence/codex_repair_multiseed_stats.json
```

### 验收清单

- `run.json` 和 `splits.json` 保存 Git SHA、配置和哈希、缓存和索引摘要、环境、每折训练/验证/测试 ID。
- `weights/` 每折有实际选中的模型参数。神经模型为 `.pt`，线性模型为 `.npz` 参数和归一化统计，时长模型为查表计数。没有保存每轮权重和优化器状态。
- `predictions.json` 包含每个外层测试试次的身份、原始及有效时长、真值、预测、分数与适用的概率。另有 `predictions.npy` 和 `labels.npy`。窗口基线额外保存 `windows/` 中所有窗口的 ID、标签和 logits。
- `epochs.jsonl`、`run.log`、`metrics.json` 和 `manifest.json` 应齐全。内容检查覆盖逐轮选模、逐试次指标重算、跨场次身份、文件摘要。验收后的 `github_receipt.json` 位于 ZIP 外，记录远端链接、归档哈希和验证时间。
- 请交回 Git SHA、审计 JSON、包含 Release 链接的回执、统计 JSON 和失败项。出现权限、传输、显存或数据错误时报告原始报错，切勿静默降配或改用历史分数。
