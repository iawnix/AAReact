# 固定旧特征和旧参数：加入 24 条数据后的 SHAP 对照

## 核心结果

只比较 A（326 条训练）与 D（350 条训练），两组相同的 443 个特征及列顺序、参数和随机种子。
模型来自 `/home/iaw/DATA2/AAReact/train/output/Data_All4/four_way_comparison_20261105`，本次仅解释已保存模型，没有重新训练或调参。

extra RMSE 从 0.4596 升至 0.6038，MAE 从 0.2679 升至 0.3628。
64 条中 36 条绝对误差增大，28 条减小。
平均有符号误差（预测减真实）从 0.0790 变为 0.0521；
平均预测变化为 -0.0269，平均绝对预测变化为 0.2994。
恶化最大的 5 条占所有正向平方误差增量的 76.8%，
此比例分母不包含改善样本的负增量，不是净增量比例。

| split | n | rmse_326 | rmse_350 | mae_326 | mae_350 | worsened | improved |
|---|---|---|---|---|---|---|---|
| extra | 64 | 0.4596 | 0.6038 | 0.2679 | 0.3628 | 36 | 28 |
| test | 82 | 0.2184 | 0.2189 | 0.1514 | 0.1475 | 32 | 50 |
| added_24 | 24 | 0.3888 | 0.0450 | 0.2504 | 0.0290 | 4 | 20 |

新增 24 条在 A 中未见、在 D 中参与训练，其误差下降是训练内拟合变化，不能作泛化提升证据。

## 共同背景与分解方法

使用完整公共 326 条作为两组相同的背景，未抽样；显式设置 interventional TreeSHAP、raw DDG 输出。
两组基准值分别为 0.252509、0.252454，基准变化为 -0.000055 kcal/mol。
每个样本满足：预测变化 = 基准变化 + 所有特征的 SHAP 变化 + 数值残差。
单模型重构最大绝对残差分别为 1.12e-06、1.57e-06，
源自树计算的浮点精度；预测同时核对了上一次实验保存文件。

为了把贡献变化与实际误差关联，令 eA/eD 为预测减真实，按恒等式分解：
`eD² − eA² = (eD + eA) × (预测D − 预测A)`。
每个特征的分摊为 `(eD + eA) × ΔSHAP`，另保留基准与数值残差项。
这是对已发生误差变化的代数分摊，不是因果效应，也不是对平方损失单独计算的 SHAP。
正数表示这一分量在本次分解中增加误差，负数表示抵消；各项可相互抵消。

## extra 特征变化

正向 MSE 增量分摊最大的八个特征：

| feature | family | role | mean_abs_shap_326 | mean_abs_shap_350 | mean_delta_shap | delta_mse_allocation |
|---|---|---|---|---|---|---|
| REA_BCUT2D_MWHI | rdkit | REA | 0.1058 | 0.0660 | 0.0482 | 0.0643 |
| CAT_XTB1 | xtb | CAT | 0.0318 | 0.0425 | 0.0069 | 0.0195 |
| REA_MaxAbsEStateIndex | rdkit | REA | 0.1029 | 0.1123 | -0.0513 | 0.0106 |
| CAT_XTB2 | xtb | CAT | 0.0203 | 0.0228 | 0.0027 | 0.0076 |
| CAT_ACSF31 | acsf | CAT | 0.0123 | 0.0151 | 0.0022 | 0.0065 |
| REA_MaxEStateIndex | rdkit | REA | 0.0214 | 0.0186 | -0.0056 | 0.0052 |
| CAT_MolLogP | rdkit | CAT | 0.0098 | 0.0060 | 0.0004 | 0.0045 |
| CAT_BertzCT | rdkit | CAT | 0.0122 | 0.0108 | -0.0005 | 0.0043 |

分子角色汇总（REA=反应物、CAT=催化剂、SOL=溶剂、condition=温度/压力）：

| group | mean_delta_shap | delta_mse_allocation |
|---|---|---|
| REA | -0.0099 | 0.0713 |
| SOL | -0.0017 | 0.0032 |
| CAT | -0.0149 | 0.0748 |
| condition | -0.0004 | 0.0040 |
| baseline | -0.0001 | -0.0000 |
| numerical residual | -0.0000 | 0.0000 |

![特征贡献变化](extra_feature_contributions.png)
![误差变化及分摊](extra_error_changes.png)

## 恶化样本

按平方误差增量排序的前五条：

| DATA_ID | REA_NAME | CAT_NAME | SOL_NAME | true_DDG | pred_326 | pred_350 | delta_se |
|---|---|---|---|---|---|---|---|
| IAW00000706 | REA-13 | CAT-36 | SOL-2 | -0.5726 | -0.2036 | 1.5033 | 4.1733 |
| IAW00000808 | REA-14 | CAT-36 | SOL-2 | -0.6198 | -0.3198 | 1.2755 | 3.5021 |
| IAW00001012 | REA-16 | CAT-36 | SOL-2 | -0.5198 | -0.2036 | 1.2001 | 2.8578 |
| IAW00001308 | REA-19 | CAT-31 | SOL-2 | 1.0614 | 1.0045 | 0.3343 | 0.5256 |
| IAW00000604 | REA-12 | CAT-36 | SOL-2 | -0.6818 | 1.1444 | 1.2635 | 0.4495 |

![IAW00000706 的贡献对照](case_1_IAW00000706.png)

![IAW00000808 的贡献对照](case_2_IAW00000808.png)

![IAW00001012 的贡献对照](case_3_IAW00001012.png)

## 重点定位：催化剂组合差异

按 extra 平方误差净增量排序，CAT-36 组最大。拆分后的指标如下：

| group | n | rmse_326 | rmse_350 | worsened | delta_sse |
|---|---|---|---|---|---|
| CAT-36 | 8 | 0.6867 | 1.4238 | 8 | 12.4461 |
| 其余 extra | 56 | 0.4171 | 0.3564 | 28 | -2.6325 |

这是观察结果后进行的诊断分组，未从原评估中剔除任何样本；整体 RMSE 仍报告全部 64 条。
组内多条样本共享催化剂和条件，不能当作互相独立的随机重复来推断统计显著性。

新增 24 条的催化剂为 CAT-1, CAT-35，
extra 催化剂为 CAT-2, CAT-13, CAT-3, CAT-36, CAT-41, CAT-30, CAT-31。
两部分的反应物集合相同，但催化剂覆盖不同；每个新反应物只有三条新增训练记录。
在最差催化剂组与新增数据间，按反应物、溶剂、温度、压力匹配得到 8 对记录。

![不同催化剂的配对预测](matched_catalyst_predictions.png)

配对表记录了两组的真实值和预测，说明应检查同一新反应物在不同催化剂下的响应差异。
这与“模型在少量催化剂上学到的新反应物响应，没有稳定推广到其他催化剂组合”的解释相符，
但当前没有计算因果效应或 SHAP 交互值，不能证明某一特征或某一新增样本是唯一原因。

## 特征分布与解释边界

下图展示正向误差增量分摊前六个特征在原 326 条、新增 24 条和 extra 上的分布。
完整表包含均值、范围、相对原 train 标准差的均值偏移及超出原 train 范围的比例。
范围重合并不等于联合分布相同；超出范围也不自动意味着标签有误。
metadata_coverage.csv 记录反应物、催化剂、溶剂、温度、压力的覆盖，便于检查组合差异。

![特征分布](feature_distributions.png)

SHAP 描述模型如何使用特征，不证明化学因果关系。相关描述符会分摊贡献，
interventional 背景替换也可能形成实际未出现的特征组合；应优先结合角色/描述符家族汇总看。
这里的分组是逐列 SHAP 求和，不是重新计算的分组 Shapley 值。
报告针对本次固定划分和两个已拟合模型，不推广为“新数据必然有害”。
extra 已被多次查看，当前为诊断分析，不是未接触的盲测；本次未用 extra 重新选择模型或特征。

## 文件与复现

- sample_changes.csv / extra_samples_ranked.csv：预测、真实值、误差及变化，包含化学分组信息。
- feature_contribution_changes.csv / group_contribution_changes.csv：三类评估集的特征/组贡献变化及误差代数分摊。
- *_shap.csv / delta_shap.csv：逐样本、逐特征 SHAP 与差值。
- worst_cases_feature_details.csv：最差三例的全部特征值、两模型 SHAP 和误差分摊。
- feature_distributions.csv / metadata_coverage.csv / extra_by_*.csv：分布和分组结果。
- worst_catalyst_subgroups.csv / matched_added_extra.csv：最大误差增量催化剂组与新增数据的配对诊断。
- analysis_arrays.npz / manifest.json：完整背景与解释矩阵、样本 ID、特征顺序、版本、源文件哈希及加和核对。
- PNG/SVG：可直接查看或导出的图。

```bash
MPLCONFIGDIR=/tmp/aareact-mpl \
/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python \
  train/script/analyze_data_all4_shap.py \
  --output-dir train/analysis/Data_All4/shap_frozen_features_repeat
```

输出目录须不存在；原模型及其预测文件保持不变。
