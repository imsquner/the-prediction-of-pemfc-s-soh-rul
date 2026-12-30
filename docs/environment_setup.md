# 环境与运行说明

推荐 Python 3.10–3.12。轻量 CI 使用 Python 3.11。以下 PowerShell 命令从仓库根目录执行。Linux 和 macOS 可将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python`，并使用对应的环境变量语法。

## 安装与最小检查

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe scripts/smoke_test.py --include-training-model
```

只检查 `model.py` 时可仅安装 `torch` 并省略 `--include-training-model`。如需运行特征重要性分析，另装 `requirements-catboost.txt`。测试依赖合成输入，不读取归档数据和权重。依赖未锁定为原实验版本。

## 使用真实数据前

先核查[数据授权](../DATA_LICENSE.md)及[模型说明](../MODEL_CARD.md)。请在独立工作副本中操作，避免覆盖已有结果。运行 `python data_processing.py` 可由 `data/` 和 `datatest/` 生成 FC1、FC2 的处理文件。已有匹配 NPZ 时可跳过。`train.py` 从 `processed_results/FC1/` 和可选的 `processed_results/FC2/` 选择最新匹配文件，请核对日志中的文件名、特征顺序和配置。

## 仅评估

先确认可信的检查点位于 `train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/models/best_model.pth`。

```powershell
$env:EVAL_ONLY = "1"
& .\.venv\Scripts\python.exe train.py
```

加载失败后程序可能继续生成输出。核对日志中成功加载的轮次，若缺少成功记录或出现加载错误，请弃用输出。评估仍可能写入实验目录的 `csv_files/`、`images/`、`tables/`、`logs/` 和 `configs/`。

## 重新训练

仅在明确需要新实验且已隔离归档时执行。训练可能更新 `models/best_model.pth`。

```powershell
Remove-Item Env:EVAL_ONLY -ErrorAction SilentlyContinue
& .\.venv\Scripts\python.exe train.py
```

当前代码含评估集校正，原样运行不能消除[评估限制](../MODEL_CARD.md)。
