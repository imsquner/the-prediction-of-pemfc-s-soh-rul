# 开源审核报告

**2026-12-30 审核建议：保留草稿，授权及科研披露复核完成前暂缓合并、发布和申请。** 以下记录对应审核时点，合并前应以 GitHub 最新提交为准。

## 可核验事实

- [PR #2](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/pull/2) 从 `codex/oss-readiness` 指向 `main`。本次复核基线为 [main 的 196a6bd](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/commit/196a6bd4afd2f714a97a04131bee4623b3f36f29) 和 [修订前的 e022a2f](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/commit/e022a2f6ae485d08fb5290a2fc8924280c8528e0)。方法图、PDF、数据、检查点和实验结果在基线中已存在。
- 截至 2026-12-30 创建 PR #2 后，公开仓库有 7 个 Star、1 个 Fork、1 名订阅者、0 个独立开放 Issue、1 个开放草稿 PR（#2）、0 个已合并 PR 和 0 个 Release。核验方法见[申请证据](CODEX_FOR_OSS_APPLICATION_EVIDENCE.md)。
- [原轻量 CI](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/actions/runs/52688175835) 在 `e022a2f` 通过。该次只编译 `model.py`、`data_processors.py` 和 `scripts/`，用合成张量测试 `ImprovedGRUModel`。审核时另外用 Python 3.12.16 编译了该提交中全部 15 个 Python 文件。
- 本次修订扩展了[轻量检查](../.github/workflows/ci.yml)。请在 [PR Checks](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/pull/2/checks) 按当前提交核对结果。检查不验证真实数据、训练效果、权重加载或授权。
- [数据登记](../DATA_LICENSE.md) 列明 FC1 三份共 25,551,039 字节，FC2 两份共 22,692,721 字节。基线有 11 个超过 5 MB 的文件，合计 239,516,350 字节，最大文件 54,816,044 字节。另有合并数据、处理后 CSV/NPZ、含真值的预测文件和训练检查点。

## 科研证据边界

[模型说明](../MODEL_CARD.md) 记录了归档指标和预测 CSV 复算范围。FC1 使用同段测试真值拟合残差校正，R² 从 -1.148863 变为 0.574405。FC2 用全序列拟合目标标准化器，展示段与汇总表的统计区间不同。FC1 参考 RUL 来自外推。复算已有预测无法证明模型的独立泛化性能。

本次修改仅涉及说明、模板、检查与依赖清单。未改变训练、评估或预处理逻辑，未修改实验归档。`EVAL_ONLY` 加载失败仍可能继续运行，参见[运行注意事项](environment_setup.md)。

## 合并前待维护者确认

- [ ] 核对 [MIT 版权行](../LICENSE)、共同作者、机构权属和[第三方材料](../THIRD_PARTY_NOTICES.md)。作者与引用信息确认后再决定是否加入 `CITATION.cff`。
- [ ] 对 FC1、FC2、衍生文件、权重、日志和图表逐项确认再分发依据。如授权不足，另行决定已有副本与 Git 历史的处置方案。确认作者邮箱等历史元数据是否符合公开意愿。
- [ ] 复核指标披露及图注，确认最新提交的 CI 结果并记录审核意见。是否转为正式评审及合并由维护者决定。

## 发布与申请分别确认

- [ ] 在干净环境验证依赖、实际特征和检查点加载。若主张独立预测性能，须先完成未用测试目标拟合的评估。
- [ ] 根据[发布草稿](RELEASE_NOTES_DRAFT.md)确认可发布范围。根据[申请草稿](CODEX_FOR_OSS_APPLICATION_DRAFT.md)重新核对申请人身份、项目统计及适用条件。发布和提交申请均需单独决定。
