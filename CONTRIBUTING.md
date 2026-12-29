# Contributing

感谢关注本研究型 PEMFC 预测工具。提交前请先说明问题、运行环境和可复现步骤。

## 开发建议

1. 使用 Python 3.10–3.12 虚拟环境安装 `requirements.txt`。
2. 先运行 `python scripts/smoke_test.py` 和 `python -m compileall -q .`。
3. 不要提交真实凭据、私有数据、临时日志、模型权重或大规模训练产物。
4. 保持实验数据、随机种子、配置和输出路径可追溯，不修改历史实验结论。

## Pull Request

请说明改动范围、验证命令、是否改变科研逻辑，以及尚需人工复核的事项。研究结果、数据来源和许可证相关改动需要维护者确认。
