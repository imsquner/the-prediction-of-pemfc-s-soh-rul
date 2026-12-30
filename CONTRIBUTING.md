# 参与贡献

当前贡献者见 [CONTRIBUTORS.md](CONTRIBUTORS.md)。请在 Issue 或 PR 中说明问题、运行环境及可复现步骤。请勿提交凭据、私人授权文件、实验数据副本、训练权重或临时日志。

## 提交前检查

建议使用 Python 3.10–3.12 虚拟环境，在仓库根目录运行下列命令。最后一条命令使用 Bash 和 GNU xargs，与 Ubuntu CI 一致。

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py --include-training-model
git ls-files -z -- '*.py' | xargs -0 -r python -m py_compile
```

PowerShell 中可用 `git ls-files -- '*.py' | ForEach-Object { python -m py_compile $_; if ($LASTEXITCODE) { throw $_ } }` 检查语法。新增 Python 文件应先加入 Git 索引。最小测试不使用实验数据、检查点或训练过程。可选 CatBoost 依赖见 [环境说明](docs/environment_setup.md)。

## Pull Request

说明改动范围、验证命令、科研逻辑影响及未验证事项。实验报告应记录输入版本、随机种子、实际特征顺序、拟合与评分区间和输出路径，避免覆盖历史结果。数据、权重及许可证变更请先核对[数据登记](DATA_LICENSE.md)和[第三方材料](THIRD_PARTY_NOTICES.md)，由维护者确认授权。
