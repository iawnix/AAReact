# Data_All4 独立调参和训练

新增入口：`bash train/9_tune_data_all4.sh`。默认搜索 XGBoost + RDKit/xTB/ACSF，
200 次 Optuna trial，5 折交叉验证，seed=1，每个模型使用 5 个 CPU 线程。
可从任意工作目录调用入口。三套流程分别为：

| 入口 | 用途 |
|---|---|
| `train/1_train_ml_model.sh` | 原 Data_All 训练流程 |
| `train/8_train_data_all4.sh` | Data_All4 使用原 Data_All 超参数的基线 |
| `train/9_tune_data_all4.sh` | Data_All4 折内特征筛选、重新调参、最终训练 |

## 划分与筛选

只在 manifest 指定的 350 条训练记录内部交叉验证，按 BATCH=0/2 分层，
每折约 280 条拟合、70 条验证；24 条新增 BATCH=2 分配到各折。
82 条 test、64 条 extra 和 830 条 pool 不参与筛选、参数搜索或候选排名。
历史 BATCH=1 的 28 条保留在源数据中，不参与本实验。

从 `DataSet/Data_All4/2_raw_features/` 读取原始描述符，不使用已经在全部
350 条数据上筛选的 `3_data_for_train/` 矩阵。
每个 CV 折只在其训练部分执行：删除非有限/超出 float32 范围的列、
删除常量列、用 `f_regression` 排序。RDKit 固定去掉 `CAT_Ipc`。
RDKit 保留至多 256 个、SOAP 256 个、ACSF 128 个描述符；xTB 保留清洗后的全部列。
TEMP、PRESSURE 始终保留，拼接时只放一次，位于最终特征末尾。
每折筛选结果仅在该折内缓存供各 trial 复用，不共享其他折的拟合结果。
验证/预测数据如出现已选列的无效值会报错，不根据这些数据重新筛选。

本版只搜索模型超参数，筛选方法和 k 在一次搜索中固定。
可通过 `--rdkit-k`、`--soap-k`、`--acsf-k` 设定另一套筛选规模，需使用独立运行目录；
如比较多套 k，也必须按训练 CV 分数选择，不能根据 test/extra 结果调 k。
树模型沿用原流程，不增加标准化。参数范围复用 `src/util/train_tools.py`，
搜索目标为 `mean(CV RMSE) + 0.1 × std(CV RMSE)`。

所有候选完成搜索后，按 CV 目标选择一个候选；在全部 350 条训练记录上重新拟合
selector 和模型，随后才评估 test/extra、预测 pool。模型和 selector 必须成对使用。
新 selector 对应的特征顺序可能不同于旧矩阵，不能直接将旧 `.npy` 输入新模型。

同一个随机 CV 被用于搜索和排名，其分数属于模型选择分数，不是嵌套 CV 的无偏性能估计。
BATCH 分层也不保证未知催化剂/反应物的结构外推性能。
原 82 条测试曾用于历史模型比较，适合固定基准对照，不应宣称为从未使用过的新盲测。

## 使用

```bash
# 默认运行：200 trials；不覆盖旧基线
bash train/9_tune_data_all4.sh

# 完整比较：3 个模型 × 15 种组合 × 150 trials × 5 folds
bash train/9_tune_data_all4.sh --models xgb lgb rf --descriptors all --n-trials 150

# 只搜索，不读取测试标签进行评估
bash train/9_tune_data_all4.sh --phase search \
  --output-dir /home/iaw/DATA2/AAReact/train/output/Data_All4/my_search

# 读取上一次搜索保存的配置/最佳候选，完成训练和最终评估
bash train/9_tune_data_all4.sh --phase finalize \
  --output-dir /home/iaw/DATA2/AAReact/train/output/Data_All4/my_search
```

默认新建 `train/output/Data_All4/tuned_<运行时间>/`。手动指定目录时，
搜索要求目录不存在；finalize 要求搜索完成且尚未最终训练。输入文件哈希必须与搜索时相同。
finalize 使用保存的配置，命令行上的模型、k、seed 等搜索参数不会覆盖原配置。
当前不支持中断后自动续搜，失败时保留 SQLite trial 记录和错误状态，不会混入下一次运行。

```text
tuned_<运行时间>/
├── run_config.json          # 搜索设置、数据哈希、依赖版本
├── status.json              # searching/search_complete/complete/failed
├── cv_splits.json           # 每折训练和验证 DATA_ID
├── fold_selectors/          # 每折各描述符的筛选结果和拟合 ID
├── search/<模型_描述符>/    # study.db、trials.csv、best_params.json
├── cv_ranking.csv           # 仅以 CV 排名
├── search_results.json
├── best_candidate.json
└── final/
    ├── selector.json        # 在完整 350 条训练集上拟合
    ├── model.pkl
    ├── metrics.json
    ├── train_predictions.csv
    ├── test_predictions.csv
    ├── extra_predictions.csv
    ├── pool_predictions.csv
    └── run_manifest.json
```

pool 输出按原 DATA_ID 顺序保存，只有预测值，没有不确定性评分。
本次是在同一轮标签上重新调参，不是新增标注的主动学习第 2 轮。

## 2026-11-05 首轮结果

正式运行目录：`train/output/Data_All4/tuned_20261105_xgb_rdkit_xtb_acsf/`。
本次只搜索 XGBoost + RDKit/xTB/ACSF，共完成 200 trials、5 折 CV，
没有执行全部 45 种模型/描述符组合的搜索。
最佳 trial 编号为 180（从 0 开始计数），CV RMSE 均值 0.3881、标准差 0.0644，
带标准差惩罚的目标值为 0.3945。

| 指标 | 原 Data_All 超参数基线 | 本次 Data_All4 重新调参 |
|---|---:|---:|
| train RMSE（350 条） | 0.0753 | 0.1010 |
| test RMSE（82 条） | 0.2143 | 0.2565 |
| extra RMSE（64 条） | 0.6138 | 0.7292 |

本次调参没有改善固定测试集和 extra 的误差。新结果作为独立实验保存，
没有替换旧模型，也没有根据 test/extra 分数继续调整参数。
正式运行已核对 200 个 trial 完成状态、每折 ID、数据文件哈希，
并重新加载最终模型和 selector，复现了四类数据的全部预测。

## 旧、新参数的公平 CV 对照

已新增 `train/script/compare_data_all4_cv.py`，在相同折内筛选、相同模型随机种子下，
配对比较旧参数与新参数。CV 划分种子为 1、12、42，分别统计 BATCH=0/2。
结果保存在 `train/output/Data_All4/cv_comparison_20261105/`，详见该目录 README。

三个划分的整体 OOF RMSE 均值：旧参数 0.3747，新参数 0.3918。
原调参目标在三个划分中也均为旧参数更好；本次 200 次搜索没有超越已有基线。
新增 24 条样本每折均有 19～20 条进入训练，并未遗漏。
BATCH=2 的平均 OOF RMSE 从 0.5813 降为 0.5651，但 MAE 从 0.4108 升为 0.4229。
这只是同一训练集的划分敏感性比较，没有重新使用 test/extra 选择参数。

## 补充：不加入新数据的旧模型

在同一组公共 326 条 train、82 条 test 和 64 条 BATCH=3 extra 上，三种方案为：

| 方案 | 实际训练条数 | 公共 train RMSE（326 条） | test RMSE | extra RMSE |
|---|---:|---:|---:|---:|
| 旧参数，不加入新数据，重新训练 | 326 | 0.0790 | 0.2184 | 0.4596 |
| 旧参数，加入新数据，重新训练 | 350 | 0.0766 | 0.2143 | 0.6138 |
| 加入新数据后重新调参并训练 | 350 | 0.1024 | 0.2565 | 0.7292 |

公共 train 仅评估三组都参与训练的原始 326 条 BATCH=0，不含新增 24 条。
这是最终模型的训练内拟合误差，不是 OOF 或泛化指标；第二、三组仍由 350 条数据训练。
沿用旧参数加入数据后，公共 train 和 test 略有改善，extra 变差，并非所有指标均下降。

326 条方案使用原 selector，重训后与保存的旧模型在 test/extra 上的预测完全一致。
extra 性能下降在加入新数据时就已出现；但该步骤也重新拟合了 selector，
不能仅将原因归于新增数据。此次为已有方案评估，没有按 extra 分数修改参数。
详细结果见 [三组对比报告](output/Data_All4/three_way_comparison_20261105/README.md)，
复现入口为 `train/script/compare_data_all4_extra.py`。

## 补充：固定旧特征的第四组与新增 24 条对齐

新增第四组固定原 326 条方案的特征列、顺序和旧参数，用全部 350 条训练，
不重新筛选特征。四组均使用相同的公共 train/test/extra/新增 24 条样本。

| 方案 | 公共 train RMSE（326） | test RMSE（82） | extra RMSE（64） | 新增 24 条 RMSE |
|---|---:|---:|---:|---:|
| 旧参数、旧特征，仅训练 326 条 | 0.0790 | 0.2184 | 0.4596 | 0.3888（未见） |
| 旧参数、重筛特征，训练 350 条 | 0.0766 | 0.2143 | 0.6138 | 0.0530（已训练） |
| 重新调参及筛选特征，训练 350 条 | 0.1024 | 0.2565 | 0.7292 | 0.0799（已训练） |
| 固定旧参数和旧特征，训练 350 条 | 0.0763 | 0.2189 | 0.6038 | 0.0450（已训练） |

固定旧特征后，extra RMSE 仍由 0.4596 升至 0.6038，说明此次下降并非仅由特征重筛导致。
新增 24 条对第一组是未见样本，对其余三组是训练样本，该列不能作为公平的泛化比较；
公共 train 同样仅表示训练内拟合误差。

结果见 [四组完整报告](output/Data_All4/four_way_comparison_20261105/README.md)，
新增 24 条逐样本横向对齐见该目录 `added_24_aligned_predictions.csv`。
`train/script/compare_data_all4_extra.py` 当前复现四组实验；原三组历史结果保留。

## 固定特征的 SHAP 诊断

已用相同的公共 326 条背景解释 326/350 条模型，覆盖 extra、test 和新增 24 条。
extra 恶化主要集中于 CAT-36 的 8 条，其余 56 条整体 RMSE 从 0.4171 降至 0.3564。
最差三例中反应物描述符的贡献翻转，催化剂特征也上推预测；新增数据与 extra
覆盖相同新反应物，但催化剂组合不同。当前证据支持局部推广不稳定的诊断假设，不能作因果结论。

详见 [SHAP 结果解读](analysis/Data_All4/shap_frozen_features_20261105/INTERPRETATION.md)
和 [完整分析](analysis/Data_All4/shap_frozen_features_20261105/README.md)。
本次没有修改模型、特征筛选或原评估划分。
