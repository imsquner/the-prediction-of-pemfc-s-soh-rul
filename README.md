<div align="center">
  
  <h1>🔋 PEMFC Integrated GRU Prognostics Toolkit</h1>
  
  <p>
    <strong>一个用于质子交换膜燃料电池（PEMFC）堆电压预测、SOH/RUL 估计与未来无工况滚动外推的综合工具集。</strong>
  </p>

  <p>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=yellow" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/network/members"><img alt="Forks" src="https://img.shields.io/github/forks/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=orange" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/issues"><img alt="Issues" src="https://img.shields.io/github/issues/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=red" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/imsquner/the-prediction-of-pemfc-s-soh-rul?style=flat-square&color=blue" /></a>
    <a href="https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul"><img alt="Python" src="https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square" /></a>
  </p>

  <a href="docs/images/pemfc-method.png"><img src="docs/images/pemfc-method.png" alt="PEMFC 堆电压预测、滚动外推和剩余寿命估计流程" width="100%" /></a>
  <br/>
  <a href="docs/images/pemfc-method.pdf">查看 PDF</a>
</div>

图 b 展示 FC1 前 600 小时的电压小时均值。图 c 的电堆由 AI 辅助绘制，图 f 的寿命阈值交点为示意。网络结构和阈值取自 [train.py](train.py) 的默认配置，图 g 单独列出[归档指标](train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/tables/metrics.csv)。

## 📌 项目背景 (Background)

质子交换膜燃料电池（PEMFC）在长期运行中，其电堆电压会随着材料老化而逐渐下降。准确预测 PEMFC 的 **SOH（健康状态，State of Health）** 和 **RUL（剩余使用寿命，Remaining Useful Life）** 对于制定预测性维护策略、降低系统运行成本具有重大意义。

本仓库提供一套面向研究复现的 PEMFC 预测工具，覆盖数据处理、GRU 时序建模、评估和可视化。它可以在缺失未来具体工况的情况下，通过滚动外推（Rolling Extrapolation）探索燃料电池性能的长期预测。当前状态是研究原型，不是已部署的工业系统。

## 🔬 核心技术剖析 (Technical Details)

### 1. 数据清洗与时序滤波 (Data Filtering)
由于真实的燃料电池传感器数据会伴随大量的毛刺与高频噪声，本工具流内置了**平滑滤波机制（如 100-point rolling average）**。这不仅能消除硬件采集带来的突变跳跳点，同时也为深度学习模型提供了更加稳定、反映真实衰减趋势（Degradation Trend）的 SOH 标签。
<div align="center">
  <img src="docs/FC1_voltage_overlay.png" width="900" alt="Stack Voltage Time Series Filtering Overlay" />
  <p><em>▲ 滤波前后的电压劣化衰减趋势效果检查（蓝色为原始数据，红色为滤波处理后特征，消除了由于工况和硬件引起的电压尖峰）</em></p>
</div>

### 2. 传感器参数关联与特征重要性分析 (Feature Importance)
仓库归档了基于 `CatBoost` 的多维度运行工况（温度、压力、流量等）特征重要性分析。归档报告显示，内部温度 (`iTnH2`) 在该次分析中的重要性最高。这些结果用于辅助解释，不构成独立复现或工程验收结论。对应报告见 `catboost_results/analysis_report_20260420_122132.txt`。
<div align="center">
  <img src="catboost_results/feature_importance_20260420_122113.png" width="900" alt="Importance of PEMFC Monitoring Parameters" />
  <p><em>▲ 基于 CatBoost 的 PEMFC 多维特征重要性分析（Feature Importance）</em></p>
</div>

## 实验结果

<div align="center">
  <img src="train_results_paper/gru_pemfc_paper_experiment_fixed_r2_rul/images/fc2_half_prediction.png" alt="FC2 Model Prediction Rendering" width="100%" />
  <br/>
  <em>FC2 寿命外推预测与观测值对比</em>
</div>

## 🌟 核心特性 (Key Features)

- **数据处理到预测的脚本流程**：覆盖 CSV 读取、滤波、特征整理、GRU 训练、评估和图表输出。
- **GRU 时序预测与 CatBoost 分析并存**：训练入口以 GRU 为主，特征重要性分析由独立脚本和归档结果提供。
- **归档指标与可视化**：可输出 MAE/RMSE/MAPE/R² 以及电压、SOH/RUL 对比图。这些数字以仓库内归档文件为准。
- **可继续扩展的研究代码**：提供评估入口，便于替换模型或补充实验；仓库仍保留数据、模型和结果文件，公开范围需维护者确认。

## 🛠️ 安装与配置 (Installation)

本项目强烈建议在 Python 3.8+ 虚拟环境下运行。通过以下步骤即可快速配置开发环境。

### 1. 克隆代码仓库
```powershell
git clone https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul.git
cd the-prediction-of-pemfc-s-soh-rul
```

### 2. 构建虚拟环境并激活
```powershell
python -m venv .venv
# Windows PowerShell 下激活
& .\.venv\Scripts\Activate.ps1
# Mac/Linux 环境使用: source .venv/bin/activate
```

### 3. 安装核心依赖包
```powershell
pip install -r requirements.txt
```
> **提示**：核心依赖包含 `torch`, `pandas`, `numpy`, `scikit-learn`, `matplotlib` 等库。若要重跑 CatBoost 特征分析，还需安装 `catboost`。环境详情亦可参考 [环境与运行说明](docs/environment_setup.md)。

## 🚀 快速使用 (Usage Guide)

本工具高度集成，您无需逐个调用脚本，直接通过主入口 `train.py` 即可完成从数据处理到图表生成的全流程：

### 方案 A：直接运行预测模型（仅评估验证）
若在 `configs/` 或 `models/` 下已有预训练好的检查点（`.pth` 模型），推荐首先通过此模式验证闭环：
```powershell
$env:EVAL_ONLY="1"
python train.py
```
> 系统将会直接加载最佳参数缓存文件与模型，完成对测试集的滚动预测，并在结果文件夹下生成图表与评估报表。

### 方案 B：重置并启动全量训练
当修改了架构、需引入新数据集或调节超参数时，执行常规的训练流程（清理环境变量标志以解锁训练模块）：
```powershell
Remove-Item Env:EVAL_ONLY -ErrorAction SilentlyContinue
python train.py
```
> 大致流程：**数据预处理 -> 构建张量缓存 -> 启动 GRU 多世代训练 (包含 Early Stopping) -> 最优模型落地 -> 测试集验证 / 滚动预测外推 -> 保存日志与图像**。

## 📁 工程目录全貌 (Project Hierarchy)

```text
📦 PEMFC-Integrated-Tool
├── 📂 catboost_results/     # CatBoost特征重要性分析产物与文本报告
├── 📂 data/                 # 放置原始电池老化数据集 (请确保文件存在)
├── 📂 datatest/             # 预留用于跨环境或异构电堆测试的小批数据
├── 📂 docs/                 # 项目文档库 📖 (开发手册、阅读指引)
├── 📂 processed_results/    # 经过清洗和平滑提取后暂存的 `.npz` 张量与 `.csv` 报表
├── 📂 train_results_paper/  # 🚀 统一输出中心 (模型权重、指标表格、验证图表全览)
│   └── 📂 gru_pemfc_paper_experiment_fixed_r2_rul/
│       ├── 📂 configs/      # 参数备份与最终报告 JSON
│       ├── 📂 models/       # 产出的 best_model.pth 存档
│       └── 📂 tables/       # 指标输出 (metrics_overall.csv 等)
├── 📜 train.py              # 🎉 主程序入口，流转调度的“引擎”
├── 📜 model.py              # 深度学习网络架构层 (核心包含 GRU 类与初始化工具)
├── 📜 data_processing.py    # 将 CSV 数据切片化映射至 PyTorch Dataset 的加载器实现
└── 📜 data_processors.py    # 针对燃料电池时间序列退化特征的核心过滤器、对齐器
```

## ⚙️ 模型与数据策略 (Strategies)

为避免大量废弃模型和缓存堆积，本项目引入了严格的文件生命周期管理：
- **最优模型留存 (Model Retention)**：无论跑多少个 Epoch，结果目录永远只更新、保留泛化最优的 `best_model.pth`。
- **流水线数据缓存 (Data Caching)**：为降低内存消耗与提升加载速度，大型 CSV 会在运行初被压缩处理至 `processed_results/`，以 `.npz` 供后续模块免计算极速读取。
- **历史清扫隔离**：通过模块化时间戳 `{artifact_name}_{YYYYMMDD_HHMMSS}` 避免日志覆写；同时系统会在重新训练前提供临时目录（tmp, cache）的主动告警及归档能力。

## 📖 深入阅读 (Documentation)

欲深入探究本项目实现细节的小伙伴，请按照以下配套指南进行进阶阅读：
- 🛠 [环境与运行详细说明 (Environment Setup)](docs/environment_setup.md)
- 🗺 [源码级架构阅读路线图 (Project Reading Guide)](docs/project_reading_guide.md)

## 🤝 参与贡献 (Contributing)

欢迎研究 PEMFC 数据预测领域或对序列时间预测感兴趣的朋友进行 Fork 与 Pull Requests。
如果你在使用中遇到了 Bug，或者有对于工况预测逻辑（如：添加变工况干扰下的小波去噪）等改良提议，请不要犹豫发一个 [Issue](https://github.com/imsquner/the-prediction-of-pemfc-s-soh-rul/issues)！

## 📄 开源许可证 (License)

本项目采用 [MIT License](LICENSE) 开源许可证。允许自由的商用、修改与分发，仅需保留原作者版权声明。

## 研究原型边界与可复现说明

本仓库是用于 PEMFC 堆电压时间序列预测、SOH/RUL 探索的研究原型。它不承诺生产部署、实时安全控制或跨数据集泛化。仓库中的图表和指标是归档实验产物，不能替代独立复现实验。完整训练需要仓库数据、较长运行时间和与配置匹配的计算资源。CI 只执行语法检查和不依赖真实数据的模型前向 smoke test，不自动训练模型。

### 最小检查

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
python -m compileall -q model.py data_processors.py scripts
```

### 数据与结果

`data/`、`processed_results/`、`models/` 和 `train_results_paper/` 中的内容按现有仓库状态保留。使用者应自行核对数据来源、授权范围、配置、随机种子和输出文件。README 中的具体实验数字应以对应归档文件为准。

### 贡献入口

请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，问题反馈使用 Issue 模板，代码变更使用 Pull Request 模板。
