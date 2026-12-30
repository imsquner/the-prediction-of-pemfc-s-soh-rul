# 实验数据来源与授权登记

**再分发授权待确认。** 本页记录仓库中的数据和核查进度，不授予新的使用权。代码的 [MIT 许可](LICENSE) 不能作为转发这些数据的授权凭证。公开下载、研究使用、修改和再分发的条件须分别核实。

## 来源线索

[CatBoost 归档报告](catboost_results/analysis_report_20260420_122132.txt) 将 FC1 标为 IEEE PHM 2014 Data Challenge。可从 [dataUBFC 数据记录](https://doi.org/10.25666/DATAUBFC-2021-07-19) 核对 FC1 和 FC2。尚未核实这两组 CSV 的取得渠道、原始版本、分片转换过程及与该记录的对应关系。原作者、机构署名和适用许可均待确认。

## 仓库中的原始文件

下表以 Git 提交 `e022a2f` 为基线。Git Blob ID 用于识别仓库副本，不能证明来源或授权。

| 路径 | 字节数 | Git Blob ID |
| --- | ---: | --- |
| `data/FC1_Ageing_part1.csv` | 11,641,315 | `cc6d689e2b65c9a56fbc8a583f73b7be686c9ae5` |
| `data/FC1_Ageing_part2.csv` | 11,643,840 | `96d0c552cd7f79e381670b81b6b816b949b0d0b5` |
| `data/FC1_Ageing_part3.csv` | 2,265,884 | `cb7259693758d732f47a510d17d8d46b379659b9` |
| `datatest/FC2_Ageing_part1.csv` | 11,712,644 | `2aba9e2b60e9d6d5dea2e5eeb163ae87e7d5adae` |
| `datatest/FC2_Ageing_part2.csv` | 10,980,077 | `29632f4e4fecfdadcb10698bc8aabc9d9e66ec4b` |

FC1 三份合计 25,551,039 字节（25.55 MB），FC2 两份合计 22,692,721 字节（22.69 MB）。[FC1 质检报告](csv_raw_visualization/FC1_Raw_raw_quality_report.txt) 和 [FC2 质检报告](csv_raw_visualization/FC2_Raw_raw_quality_report.txt) 分别记录 143,862 和 127,370 条样本。FC1 第一份表头使用 `iTnH2`，后两份使用 `TinH2`，合并时须核对字段含义和缺失值。

## 同时需要核查的材料

| 路径 | 内容与待确认事项 |
| --- | --- |
| `visualization/truedata/`、`processed_results/` | 合并 CSV、处理后 CSV 和 NPZ 仍含实验序列。待确认修改和再分发条件。 |
| `train_results_paper/*/csv_files/predictions.csv` | 含真实目标列 `target` 及预测值。待确认真实序列随结果公开的权限。 |
| `train_results_paper/*/models/` | [训练检查点](MODEL_CARD.md) 的训练来源、发布主体及分发条件待确认。 |
| `csv_raw_visualization/`、`npz_visualization_fixed/`、`catboost_results/`、`catboost_info/`、`docs/` 和训练输出 | 图表、日志、报告、方法图和 PDF 的公开范围与署名待确认，见[第三方材料登记](THIRD_PARTY_NOTICES.md)。 |

## 维护者核查清单

- [ ] 分别记录 FC1、FC2 的提供方、原始链接、版本、取得日期、上游文件校验值及转换步骤。
- [ ] 核实适用条款或书面授权，逐项注明许可链接、署名、使用限制及是否允许再分发。私人通信只存放在受控位置。
- [ ] 分别核查衍生数据、真实值、权重和图表。记录确认人、日期及可公开的依据。
- [ ] 如缺少授权，先暂停新增分发，由维护者另行决定官方下载指引、合成样例、现有公开副本及历史提交的处置方案。

本次审核保留现有文件。最小检查使用合成输入，无需读取实验数据。
