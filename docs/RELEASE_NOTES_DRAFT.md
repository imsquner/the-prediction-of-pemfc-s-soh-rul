# Release notes draft

状态：已用于 GitHub Release `v0.1.0`（2026-12-30）。正式说明以该 Release 为准。

## 变更

- 文档补充安装、项目结构、研究原型限制和复现边界。
- 增加贡献指南、Issue/PR 模板、全量 Python 语法检查和两个 GRU 的合成输入测试。
- 增加 OSS readiness 与 Codex for Open Source 证据整理。
- 保留远程已发布的方法图和 PDF，并降低 README 中缺少证据的工程化表述。

## 已知限制

[模型说明](../MODEL_CARD.md) 列出 FC1 测试集校正、FC2 全序列标准化、图表区间和 RUL 外推依据。未完成独立训练复现。代码许可不证明[数据](../DATA_LICENSE.md)、权重或[其他材料](../THIRD_PARTY_NOTICES.md)可随版本再分发，授权仍待确认。

## 发布前人工检查

- 确认许可证版权主体、共同作者和第三方材料权属。
- 在干净环境确认依赖安装和 smoke test。
- 逐项核对 README 中所有性能和实验数字的来源。
- 确认数据、模型和结果文件的公开范围。
