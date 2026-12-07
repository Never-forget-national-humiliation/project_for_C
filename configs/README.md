# configs/ 实验配置

存放 BADG-Former 的超参与实验配置（yaml）。基线仓库大多用命令行参数，不在此管理。

## 计划中的配置文件

| 文件 | 用途 |
|---|---|
| `badgformer_seed_loso.yaml` | SEED 跨被试主实验 |
| `badgformer_seediv_loso.yaml` | SEED-IV 跨被试 |
| `badgformer_seed_front9back6.yaml` | SEED 主体依赖（前 9 后 6） |
| `ablation_*.yaml` | 消融实验变体 |

## 约定

```yaml
# 数据
data_root: ${DATA_ROOT}        # 从环境变量读，不写死
dataset: SEED
protocol: loso                 # loso | front9back6 | cross_session

# 特征
bands: [delta, theta, alpha, beta, gamma]
window_sec: 1
stride_sec: 1
normalize: per_trial           # 必须写清，防止泄漏

# 模型
graph:
  prior: true
  fc: shrinkage_pcc            # shrinkage_pcc | plv
  fc_computed_within: trial    # 试次内跨窗口，不用 1 秒窗
  learnable: true
  top_k: 10
gcn_layers: 2
transformer_shared_across_bands: true
d_model: 64
n_heads: 4

# 损失权重
lambda_supcon: 0.1
lambda_proto: 0.1
lambda_sparse: 1e-3
lambda_temporal: 1e-3

# 训练
seeds: [2024, 2025, 2026]
batch_size: 64
epochs: 80
lr: 1e-3
```

> 具体字段以实际实现为准。**每加一个超参，就同步写进 yaml 与论文的 implementation details**。

