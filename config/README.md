# 配置关系

`active_experiment.toml` → 生成 hyper TOML → 搜索 → BestParams 日志 / Optuna study → 生成 train TOML → 多 seed、多比例训练 → 指标、主模型分析、extra 预测。

- `dataset`：唯一数据源和 BATCH 用途，训练只允许 0，extra 只允许 1。
- `splits`：18 个划分，以及主模型参考划分。
- `hyper`：参考划分、方法、CV、试验次数；真正范围在 `hyper_space/ddg.toml` 和 `ee.toml`。
- `train`：运行目标、模型、描述符、搜索结果来源和 CPU 数。
- `features`：训练集内的特征筛选数量及常量阈值。
- `primary`：用于分析和额外预测的模型身份，不因重新运行而自动按 test 分数替换。
- `paths`：配置、模型、分析、预测、日志的输出位置；路径相对项目根目录。

`generated/` 可重新生成；搜索结果在 `train/runs/DataSet/hyper/`，不会写回搜索空间文件。`train/runs/baseline/config/` 是已完成基准结果的配套配置。

增量运行可以为 `2_generate_train_tomls.sh` 和 `train/1_train_ml_model.sh` 设置 `SEED_FILTER=24`（单个种子），并搭配 `MODEL_FILTER=xgb DESCRIPTOR_FILTER=rdkit_xtb_acsf`。不设置种子过滤时会遍历配置中的全部种子。
