# BADG-Former Protocol v2

> 当前 codex_repair 正式实验以 [v3 冻结协议](experiment_protocols.md) 为准。以下为历史协议。

## 主协议

- 数据集使用 SEED 的 62 通道、五频段 DE 表示。
- 外层采用 15 折 LOSO，每次完整留出一个被试。
- 验证集只从当前折的源被试中固定划分。
- 目标被试不参与训练、归一化、checkpoint 选择、早停和超参数选择。
- 主指标是 trial-level macro-F1，ACC、balanced accuracy 和逐类召回作为补充。
- 训练窗口只能聚合回所属 trial，不能跨集合重叠。

## 统计

被试是统计单元。多种子先在被试内汇总，再计算被试级差值。报告均值、标准差、配对差值、效应量和置信区间。多重比较使用 Holm 校正。

## 外部确认

SEED-IV 只在模型结构、超参数、训练预算和数据处理冻结后运行。跨 session 和 stimulus-holdout 作为稳健性实验单独报告。

## 结果禁止事项

不能使用测试集选择 epoch，不能混用单模型和种子集成，不能把窗口级样本当作独立统计样本，不能把目标被试统计量放入 source-only 主表。

