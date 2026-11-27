# 分析结果

- `baseline/train_metrics/`：已完成的 405 模型指标及比较图。
- `baseline/primary_model/`：基准主模型逐条预测、DDG/EE、SHAP 和解释。
- `baseline/verification.json`：405 个模型的数值复核结果。
- `DataSet/train_metrics/`：当前运行的指标和比较表，目前包含 XGBoost 单组合的 9 个划分。
- `DataSet/primary_model/`：当前主模型的逐条预测、SHAP 和图表。

额外预测位于 `train/predictions/DataSet/extra_batch1/`。BATCH=1 不参与主模型选择。
