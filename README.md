<div align="center">

  <h1>🔋 PEMFC Integrated GRU Prognostics Toolkit</h1>

  <p>
    <strong>用于质子交换膜燃料电池（PEMFC）堆电压估计、健康状态（SOH）与剩余寿命（RUL）研究的 Python 工具集。</strong>
  </p>

  <p>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=yellow" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/network/members"><img alt="Forks" src="https://img.shields.io/github/forks/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=orange" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/issues"><img alt="Issues" src="https://img.shields.io/github/issues/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=red" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=blue" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul"><img alt="Python" src="https://img.shields.io/badge/Python-3.10--3.12-blue.svg?style=flat-square" /></a>
  </p>

  <a href="docs/images/pemfc-method.png"><img src="docs/images/pemfc-method.png" alt="PEMFC 堆电压预测、滚动外推和剩余寿命估计流程" width="100%" /></a>
  <br/>
  <a href="docs/images/pemfc-method.pdf">查看 PDF</a>
</div>

图 b 展示 FC1 前 600 小时的电压小时均值。图 c 的电堆由 AI 辅助绘制，图 f 的阈值交点为示意。图 g 引用的 FC1 指标使用了测试集真值进行校正，详见[模型与指标说明](MODEL_CARD.md)。

> **研究原型。** 归档结果含同一评估集上的校正和寿命外推，不能证明独立测试性能或工业部署能力。实验数据、权重和图表的再分发授权**待确认**。参见[数据登记](DATA_LICENSE.md)和[第三方材料登记](THIRD_PARTY_NOTICES.md)。

## 快速检查

建议使用 Python 3.10–3.12 的虚拟环境，轻量 CI 使用 Python 3.11。克隆后在项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py --include-training-model
```

测试使用合成张量，检查 [model.py](model.py) 和 [train.py](train.py) 中两个不同 GRU 的输出形状与有限性。无需实验数据或检查点，不启动训练。只安装 PyTorch 时，可省略 `--include-training-model`，仅检查 `ImprovedGRUModel`。

[环境与运行说明](docs/environment_setup.md) 包含虚拟环境、评估与训练步骤。重跑 CatBoost 分析需另行执行 `python -m pip install -r requirements-catboost.txt`。

## 数据与实验流程

1. [data_processing.py](data_processing.py) 读取 `data/` 的 FC1 和 `datatest/` 的 FC2，生成 `processed_results/` 下的 CSV、NPZ。原始数据与处理版本的授权状态见[数据登记](DATA_LICENSE.md)。
2. [train.py](train.py) 选取已处理的 NPZ，使用 `PEMFCGRUModel` 训练或评估。默认输出到 `train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/`。再次运行可能覆盖归档文件，请在独立工作副本中操作。
3. 仅评估模式使用 `models/best_model.pth`（相对于上述实验目录）。检查点加载失败后程序可能继续，请检查日志中是否有成功加载记录。仓库内的归档运行关闭了 FC1 未来滚动预测。

### 电压滤波与特征分析

<div align="center">
  <img src="docs/FC1_voltage_overlay.png" width="900" alt="Stack Voltage Time Series Filtering Overlay" />
  <p><em>▲ 滤波前后的电压劣化衰减趋势效果检查（蓝色为原始数据，红色为滤波处理后特征，用于查看平滑处理对电压尖峰的影响）</em></p>
</div>

[CatBoost 归档报告](catboost_results/analysis_report_20260420_122132.txt) 中 `iTnH2` 的特征重要性为 69.56%，在该次分析中排名第一。该次 CatBoost 的测试 R² 为 -8.9001，不能用特征排名推断预测精度或因果关系。

<div align="center">
  <img src="catboost_results/feature_importance_20260420_122113.png" width="900" alt="Importance of PEMFC Monitoring Parameters" />
  <p><em>▲ 基于 CatBoost 的 PEMFC 多维特征重要性分析（Feature Importance）</em></p>
</div>

## 归档实验的评估范围

| 电压估计范围 | RMSE（V） | R² |
| --- | ---: | ---: |
| FC1 测试段，已扣固定偏差、未做残差校正 | 0.010152 | -1.148863 |
| FC1 测试段，使用同段真值拟合残差校正后 | 0.004518 | 0.574405 |
| FC2 全序列，未做残差校正 | 0.023133 | 0.696007 |
| FC2 约 300 h 后的可见预测段，按 CSV 复算 | 0.025768 | 0.046537 |

FC1 校正后结果存在测试集信息泄漏。FC2 使用全序列的目标值拟合标准化器。图中约 300 h 的分界仅用于展示。FC1 观测段未达到失效阈值，参考 RUL 659.23 h 是趋势外推值。完整指标、评估区间和复算方法见[模型说明](MODEL_CARD.md)、[FC1 明细](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/tables/metrics.csv)和[汇总表](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/tables/metrics_overall.csv)。

<div align="center">
  <img src="train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/images/fc2_half_prediction.png" alt="FC2 Model Prediction Rendering" width="100%" />
  <br/>
  <em>FC2 电压观测值与约 300 h 后的预测段对比</em>
</div>

## 许可证与参与贡献

本项目有权授权的源代码及随附文档采用 [MIT License](LICENSE)。复制或分发软件的全部或实质性部分时，须保留版权声明和许可声明。版权主体与共同作者待维护者确认。第三方数据、模型权重、图片和其他独立材料的使用及分发条件须分别核实。

- [贡献者](CONTRIBUTORS.md) · [贡献指南](CONTRIBUTING.md) · [报告问题](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/issues) · [源码阅读指南](docs/project_reading_guide.md)
- [开源审核报告](docs/OSS_READINESS_REPORT.md) · [数据授权登记](DATA_LICENSE.md) · [第三方材料登记](THIRD_PARTY_NOTICES.md)
