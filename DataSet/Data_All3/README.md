# Data_All3：固定底物外部测试实验

## 数据规模

| BATCH | REA 范围 | 行数 | 角色 |
|---:|---|---:|---|
| 0 | REA-1 | 102 | 训练 |
| 0 | REA-2、REA-3、REA-4 | 306 | 固定外部测试 |
| 合计 | REA-1 到 REA-4 | 408 | 独立实验数据 |

Data_All3 只包含 Data_All 原始 BATCH=0 中的 REA-1 到 REA-4，不是 Data_All4 的组成部分。

## 实验规则

- 训练只使用 REA-1 的 102 条记录；
- REA-2、REA-3、REA-4 各 102 条，只作为外部测试；
- 特征筛选和超参数搜索只在 REA-1 内完成；
- 目标为 DDG，模型为 XGBoost，描述符为 RDKit+xTB+ACSF。

该目录用于检验跨底物泛化，结果应与 Data_All 和 Data_All4 分开保存。

## 新底物 extra 预测

另有一项独立预测：仍使用上面的 REA-1 单底物模型，不把新数据加入训练；将 Data_All4 中 BATCH=2、BATCH=3 的新底物数据作为 extra 输入。为保证模型输入一致，extra 数据按 Data_All3 的 398 列特征契约重新整理。预测结果保存在 `train/output/Data_All3/rea1_train_new_substrates_extra/`。其中 918 条新数据里 88 条有标签，可评估模型表现，830 条仍是未标注候选数据，仅输出预测值。
