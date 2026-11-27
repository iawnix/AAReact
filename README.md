# AAReact

项目只维护 `DataSet/` 这一套数据，模型目标默认是 DDG。

| 数据 | 条数 | 用途 |
|---|---:|---|
| BATCH=0 | 408 | 划分 train/test，进行特征筛选、调参和训练 |
| BATCH=1 | 70 | extra 预测，不进入训练或调参 |

BATCH=1 包含 7 种底物、每种 10 条。缺失的 DDG 已由 EE 和温度换算，CONV 保持缺失。所有数据说明见 `DataSet/README.md`。

## 目录与配置

```text
DataSet/
  raw/                  原始输入
  data/                 清洗表、结构映射、数据检查报告
  sdf/                  按分子类别整理的 87 个结构
  splits/               固定 train/test/extra 的 DATA_ID 清单
  scripts/              清洗、特征处理、验证程序
  2_raw_features/       分子描述符
  3_data_for_train/     目标 / seed与比例 / 描述符组合
config/
  active_experiment.toml 实验总配置
  hyper_space/          DDG、EE 实际搜索范围
  generated/            自动生成的 hyper/train TOML
  scripts/              配置读取、生成程序
train/
  runs/                 模型、超参数搜索、输入快照
  analysis/             指标、预测对照表、SHAP、分析图
  predictions/          extra 预测（含 DDG 和换算 EE）
  logs/                 运行日志
  script/               分析和预测程序
src/                    模型训练与分子特征计算代码
```

`active_experiment.toml` 统一控制目标、模型、描述符、seed、测试比例、搜索方法、试验次数、特征筛选数量、主模型和输出路径。修改配置后重新生成相应文件；生成的 TOML 不宜手工维护。使用 `ACTIVE_CONFIG=/绝对路径/experiment.toml` 可指定另一份配置，分别设置输出路径即可隔离实验。

当前 3 个 seed（1、12、42）× 3 个 test_size（0.15、0.2、0.3）= 9 个划分。主划分为 seed=1、test_size=0.2（326 train / 82 test）。主模型身份明确设置为 XGBoost + rdkit_xtb_acsf。超参数仅在参考划分的 train 部分做 5 折 CV，再用于各划分训练；默认 Optuna 400 次，grid 仍可在配置中启用。

## 已保存结果

- `train/runs/baseline/`：上一次完成的 405 个模型、45 组超参数、配置和对应的 BATCH=0 输入快照。
- `train/analysis/baseline/`：405 行模型指标、主模型预测对照表、SHAP 和图表；`verification.json` 为复核记录。
- `train/runs/DataSet/`、`train/analysis/DataSet/`、`train/predictions/DataSet/`：当前特征下的运行结果。

405 = 3 模型 × 15 描述符组合 × 9 划分。所有基准模型已重新预测核对，测试 RMSE 最大差异小于 1e-15。主模型测试 RMSE=0.218418，保存的预测数值与原结果一致。xTB 重新计算存在微小数值变化，因此复核基准模型必须使用其配套输入快照，不直接替换为新计算矩阵。

本次流程验证实际完成了 XGBoost + rdkit_xtb_acsf 的 400 次搜索、9 个划分训练、主模型分析，以及 70 条 extra 预测；当前结果不是新的完整 405 模型比较。试跑主模型测试 RMSE=0.212090（精确值以指标表为准），不能据此判断其他模型的排名。

## 执行顺序

在项目根目录运行，脚本默认使用已有 Python 3.12 环境，也可通过 `PYTHON` 指定解释器。

```bash
python DataSet/scripts/prepare_data.py
bash DataSet/1_build_raw_features.sh
bash DataSet/2_build_ml_datasets.sh
bash config/1_generate_hyper_tomls.sh
bash train/0_run_hyper_search.sh
bash config/2_generate_train_tomls.sh
bash train/1_train_ml_model.sh
bash train/2_extract_train_model_metric.sh
bash train/3_plot_train_metrics.sh
bash train/4_show_model_selection_table.sh
bash train/5_predict_new_data.sh
bash train/7_analyze_selected_model.sh
```

已有特征时可跳过特征计算。完整搜索较耗时；验证单个模型组合可在 hyper、配置生成、训练入口前加 `MODEL_FILTER=xgb DESCRIPTOR_FILTER=rdkit_xtb_acsf`。每次新实验应使用独立输出目录，避免覆盖已完成结果。日志提取默认读取当前日志目录下最近一次训练日志，也可显式传入路径。

## 特征筛选与评价边界

筛选只使用每个划分的 train：去除无效和常量特征，RDKit/ SOAP 分别保留最多 256 个、ACSF 最多 128 个，xTB 保留有效特征，温度和压力始终保留；test/extra 复用同一筛选器。15 种描述符组合复用这些结果。

现有方法先在外层 train 上筛选，再在筛选后的矩阵上做 CV。因此 CV 不是“每折重新筛选”的嵌套验证，可能偏乐观；test 和 extra 不参与筛选。为保证上次结果，本次保留此方法，不把目录整理作为算法变更。
