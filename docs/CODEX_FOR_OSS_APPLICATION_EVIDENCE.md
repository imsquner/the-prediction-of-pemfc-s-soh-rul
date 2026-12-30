# Codex for Open Source 申请证据

项目为 [PEMFC 研究工具集](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul)，包含电堆电压时序处理、GRU 建模、SOH/RUL 估计和结果可视化。

## 公开记录快照

截至 2026-12-30 创建 PR #2 后，公开仓库有 7 个 Star、1 个 Fork、1 名订阅者、0 个独立开放 Issue、1 个开放草稿 PR（#2）、0 个已合并 PR 和 0 个 Release。

- [仓库元数据](https://api.github.com/repos/imsquner/the-prediction-of-pemfc-s-soh-rul) 的 `stargazers_count` 为 7，`forks_count` 为 1，`subscribers_count` 为 1。按 [GitHub 字段定义](https://docs.github.com/en/rest/activity/starring)，`watchers_count` 与 Star 数相同，不能用作订阅数。
- 分别核对[全部 PR](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/pulls?q=is%3Apr)、[开放 Issue](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/issues?q=is%3Aissue+is%3Aopen) 和 [Releases](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/releases)。API 的 Issue 列表须排除带 `pull_request` 字段的条目。编号 #2 不代表有两个 PR。
- [main 的审核基线](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/commit/196a6bd4afd2f714a97a04131bee4623b3f36f29) 发布了方法图及 PDF。[草稿 PR #2](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/pull/2) 包含贡献指南、文档、模板和轻量检查。[早期 CI 成功记录](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/actions/runs/52688175835) 仅对应 `e022a2f`。[最新检查](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/pull/2/checks) 应按提交核对。

## 能支持的表述

公开记录可以说明研究脚本、文档整理和自动化检查方面的维护工作。拟使用 Codex 协助审阅 PR、检查文档引用、构造合成测试和复核实验配置。维护者角色及投入时间由本人确认，现有数字不能推断用户规模、下载量、下游依赖或工业部署情况。

## 证据限制

- [归档指标](../MODEL_CARD.md) 包含基于 FC1 测试真值的校正和使用 FC2 全序列目标的标准化。校正后的 FC1 R² 0.574405 与校正前的 -1.148863 必须同时解释。参考寿命来自趋势外推。未完成独立训练复现。
- [数据和权重授权](../DATA_LICENSE.md)、[第三方来源](../THIRD_PARTY_NOTICES.md)、版权主体与共同作者仍待确认。
- 申请人应在提交当天重新核查资料公开性、实际维护职责、地区适用性和[项目条款](https://developers.openai.com/codex/codex-for-oss-terms)。此记录不代表已申请或获批。
