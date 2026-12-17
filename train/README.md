# 训练与分析

入口从 `0_run_hyper_search.sh` 开始；执行顺序见根目录 README。配置集中在 `config/active_experiment.toml`。

| 位置 | 内容 |
|---|---|
| `runs/baseline/` | 已完成基准的 405 个模型、参数、配置、输入快照 |
| `analysis/baseline/train_metrics/training_metrics.csv` | 全部 405 模型的训练/测试指标 |
| `analysis/baseline/primary_model/` | 基准主模型预测表、SHAP、分析图 |
| `runs/DataSet/` | 当前实验的超参数与模型 |
| `analysis/DataSet/` | 当前运行指标与主模型分析 |
| `predictions/DataSet/extra_batch1/` | 70 条 BATCH=1 预测及 DDG/EE 转换 |
| `logs/` | 对应实验的运行日志 |

基准主模型：seed=1、test_size=0.2、XGBoost、rdkit_xtb_acsf。可用 `script/verify_baseline.py` 验证 405 个模型的指标和主模型逐行预测，结果写入 `analysis/baseline/verification.json`。

当前实验完成的是一个模型/描述符组合的 18 划分验证，不是全模型搜索。完整生成训练配置时若缺少某组合的 BestParams，会明确报错；不会替它套用另一模型的参数。

新增 seed=24、36、88 的结果见 [六种子对比](analysis/DataSet/train_metrics/seed_comparison.md)，包含各测试比例下的完整结果与均值、标准差。本次沿用已有 Optuna 参数，没有重新调参；主模型配置保持 seed=1、test_size=0.2。
