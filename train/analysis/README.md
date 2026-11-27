# 训练分析结果

分析结果按训练数据集归档。当前主流程的结果在 `Data_All/`，其中：

- `selected_model/`：主模型的回归、符号准确率和 SHAP 结果；
- `train_metrics/`：全部模型/描述符的指标汇总和图表；
- `shap/`：SHAP notebook 及其输出；
- `legacy/`：早期分析 notebook 和历史图表，保留用于追溯。

## 训练指标汇总

`Data_All/train_metrics/training_metrics.csv` 保存 Data_All 的 405 次训练结果，
每行对应一个模型、描述符和划分组合：3 个模型 × 15 种描述符组合 ×
3 个随机种子 × 3 个测试比例。列中包含实验配置，以及训练集和测试集的
R²、RMSE、MAE 等指标。该文件不包含 Data_All4 的训练结果。

`train/2_extract_train_model_metric.sh` 从指定日志提取指标，默认写入此表；
重新提取会覆盖该表，也可以用第二个参数指定独立输出路径。
训练入口完成后提示的提取命令会写入同目录下带运行时间的
`training_metrics_<RUN_ID>.csv`，保留各次运行记录。
`train/3_plot_train_metrics.sh` 和 `train/4_show_model_selection_table.sh`
默认读取 `training_metrics.csv`，不会自动切换到最新的带时间文件；
分析其他运行时，分别用 `--input` 参数或 `INPUT_CSV` 环境变量指定。

## 历史文件的使用边界

`Data_All/legacy/` 按原目录来源归档，不代表其中每份旧图表都对应当前
326/82 划分。`2_ana_data_distribution.ipynb` 仍引用早期
`DataSet/AtropicAcid_416/` 数据，是历史记录，未迁移为当前数据分析。
旧的回归图和 SHAP 图也不应当作更新后的 SHAP notebook 的输出。

`selected_model/1.ipynb` 是临时绘图草稿，引用项目外的
`/home/iaw/correlation_statistics.csv`，不是正式分析入口。
当前主模型分析使用 `bash train/7_analyze_selected_model.sh`；
RDKit/xTB 模型的 notebook 使用 `Data_All/shap/1_ana_shap.ipynb`。

## Data_All4：增加 24 条数据的 SHAP 对照

`Data_All4/shap_frozen_features_20261105/` 比较固定旧特征、旧参数的 326/350 条模型，
使用完整公共 326 条作为共同背景，解释相同的 extra/test/新增 24 条。
入口为 `train/script/analyze_data_all4_shap.py --output-dir <新的目录>`。

先读 [结果解读](Data_All4/shap_frozen_features_20261105/INTERPRETATION.md)，
完整方法、图表和逐样本结果见 [分析报告](Data_All4/shap_frozen_features_20261105/README.md)。
本次 extra 恶化集中于 CAT-36 的 8 条；其余 56 条整体 RMSE 改善。
这是事后诊断，不改变全部 64 条的评估口径；SHAP 不代表化学因果关系。
