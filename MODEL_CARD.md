# PEMFC GRU 归档模型说明

**用途与限制。** 供研究者检查电堆电压估计、SOH 与 RUL 的计算流程。当前归档不能证明独立留出性能、未知未来工况下的预测能力或实际失效时间。请勿据此直接作安全控制或维护决策。**权重的公开与再分发授权待确认**，见[数据登记](DATA_LICENSE.md)。

## 检查点与输入

- [best_model.pth](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/models/best_model.pth) 共 7,281,909 字节，基线 `e022a2f` 的 Git Blob ID 为 `5ff0dcd43b4c1d4e7601f8f65e2c4431773fdf6d`。文件含模型状态、优化器状态、输入维度、轮次、验证损失及部分配置。审核仅静态检查元数据，未加载权重或重新训练。
- [实验配置](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/configs/config_20260420_122155.json) 与[训练日志](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/logs/training_20260420_122155.log) 记录 FC1 按时间划分 80% / 10% / 10%，窗口 80，单向 GRU 两层、隐藏维度 256、dropout 0.1，最佳轮次为 1。实际训练类为 [train.py](train.py) 的 `PEMFCGRUModel`。另一个 [model.py](model.py) 定义了双向 `ImprovedGRUModel`，不能混用检查点。
- 实际输入顺序为 `iTnH2 (°C)`、`air_outlet_flow`、`coolant_flow`、`current`、`time`。日志显示配置中的 `current_density` 未匹配，FC2 的第一列使用 `hydrogen_inlet_temp` 回退。复核时应检查实际列名、顺序、单位和时间对齐。
- [序列构造](train.py) 使用窗口末时刻的 `stack_voltage` 作为目标。归档运行关闭了 FC1 未来滚动预测。FC2 从约 300 h 开始展示预测，这个时间点只用于展示分段。

## 怎样解读归档指标

下表的 MAE、RMSE 单位为 V，MAPE 单位为 %。依据为 [FC1 明细](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/tables/metrics.csv)、[汇总表](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/tables/metrics_overall.csv)及[预测文件](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/csv_files/predictions.csv)。

| 范围 | MAE | RMSE | MAPE | R² |
| --- | ---: | ---: | ---: | ---: |
| FC1 测试段，残差校正前（`raw_*`） | 0.009079 | 0.010152 | 0.281552 | -1.148863 |
| FC1 测试段，残差校正后 | 0.003389 | 0.004518 | 0.105070 | 0.574405 |
| FC2 全部预测窗口，残差校正前 | 0.017246 | 0.023133 | 0.538253 | 0.696007 |
| FC2 全部预测窗口，残差校正后（`FC2_bias_adj`） | 0.017080 | 0.022486 | 0.532336 | 0.712767 |
| FC2 仅 CSV 可见预测段，残差校正前，复算 | 0.019722 | 0.025768 | 0.618388 | 0.046537 |

- **FC1 存在测试集信息泄漏。** `GRUTrainer.evaluate` 先减去 0.0138 V，得到 `raw_*` 对应的预测，再用同一测试段的真值拟合线性残差校正并评分。汇总表和最终报告采用校正后结果。固定偏差的选取依据待确认。
- **FC2 使用了整段目标信息。** `predict_dataset` 用 FC2 全序列拟合输入及目标标准化器。`FC2_bias_adj` 还使用同批真值拟合校正。两行都不足以证明完全未知目标下的跨电堆泛化。
- **复算范围。** 在 `predictions.csv` 中按 `split` 分组，保留 `target` 和 `prediction` 都有效的行。`fc1_test` 共 14,307 条，复算结果与 FC1 校正后行一致。`fc2_second_half` 共 86,405 条，首个时间点约 300.007 h。汇总表的 FC2 统计覆盖 127,290 个窗口，前段预测在 CSV 中留空。两种范围的分数不能互换。上述复算仅检查已有预测与指标的关系。
- **寿命参考值来自外推。** [运行日志](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/logs/training_20260420_122155.log#L200-L223) 显示 FC1 测试段未观测到 SOH 降至 0.96。报告中的 `true_rul` 659.23 h 来自观测序列趋势外推，预测序列经 0.995 缩放后外推约 760.21 h。两者相差约 100.99 h，不能解释为相对于实测失效时刻的误差。

## 独立验证仍需完成

1. 固定数据版本、处理脚本、特征顺序、运行环境、随机种子及检查点身份，分开保存新结果。
2. 仅用训练数据拟合标准化器，并在独立验证段确定校正参数。冻结后再评估未参与选择的测试段。跨堆实验应披露可用校准数据及时间范围。
3. 分开报告未经校正、已校正与展示区间的结果，明确是否实际观测到失效。原始归档保留供追溯。
4. `EVAL_ONLY=1` 时，检查点缺失或加载失败可能只记日志并继续。须确认日志明确记录成功加载目标轮次，否则应弃用该次结果。仅在来源可信且授权已核实的环境中加载权重。
