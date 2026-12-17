# 当前数据集

项目现在只使用 `DataSet/` 根目录下这一套 478 条记录，目录不再嵌套数据版本名。原始输入、清洗表、结构文件和训练划分都从这里读取。

## 数据状态

| BATCH | 数量 | 用途 | DDG 状态 | CONV 状态 |
|---:|---:|---|---|---|
| 0 | 408 | 固定训练/测试基准 | 实测 | 实测 |
| 1 | 70 | 额外预测集（7 种新反应底物） | 由 EE 换算 | 缺失 |

BATCH=1 包含 `REA-5` ~ `REA-11`，每种 10 条；全集催化剂与底物分别采用连续编号 `CAT-1` ~ `CAT-60` 与 `REA-1` ~ `REA-11`（新旧编号对照见 `manifests/renumber_mapping.json`）。

## DDG 和数据来源

本项目采用实验提供者确认的 `EE = (S - R) / (S + R)`，保存为小数，百分数为 `100 × EE`。正值表示 S 为主，负值表示 R 为主。与现有同号换算一致，`DDG = ΔG‡R - ΔG‡S`。

原始 BATCH=1 只有 EE。清洗表中的 `DDG` 由下式补齐：

```text
DDG = 2 × 0.001987 × (TEMP + 273.15) × atanh(EE)
```

`DDG_SOURCE` 区分 `measured` 与 `derived_from_EE`，`DDG_RAW` 保存原始 DDG。`CONV` 无法由 EE/DDG 推导，BATCH=1 保持缺失并标记为 `missing`。

## 默认划分

`splits/baseline.json` 记录主划分 `seed=1、test_size=0.2` 的 326/82 划分：

- `train`：326 条 BATCH=0；
- `test`：82 条 BATCH=0；
- `extra`：70 条 BATCH=1。

完整数据处理流程还会按 `config/active_experiment.toml` 生成 6 个 seed（1、12、24、36、42、88）和 3 个测试比例（0.15、0.2、0.3），共 18 个 BATCH=0 划分。每个划分都共享同一组 70 条 BATCH=1 `extra` 数据。

## 目录

- `raw/`：原始 CSV；
- `data/`：清洗主表、特征输入表、实体目录和质量报告；
- `sdf/`：按 CAT、SOL、PRO_R、PRO_S、REA 分类的结构文件；
- `2_raw_features/`：分子描述符原始特征；
- `3_data_for_train/`：按目标、划分和描述符组合整理的训练文件；
- `splits/`：主划分和 18 个配置划分清单（`baseline.json`、`catalog.json`）；
- `manifests/`：SDF 和数据清单。

## 重新生成

```bash
bash DataSet/1_build_raw_features.sh
bash DataSet/2_build_ml_datasets.sh
```

默认会生成 DDG 和 EE 两个目标，每个目标包含 4 类单一描述符及其 11 种组合。需要改变目标时，修改总配置的 `dataset.targets`。

## 清洗重建与结构映射

`python DataSet/scripts/prepare_data.py` 从原始表重建主表和特征输入；`data/entity_catalog.csv` 提供命名分子的结构，`data/extra_structures.csv` 提供新底物及对应 R/S 产物的明确 SMILES 映射。没有产物 SDF 的记录保持产品名称缺失，不伪造结构文件。

已有划分的 DATA_ID 清单会在重建时核对。输入行顺序或数据成员发生变化时直接报错，避免测试集悄然改变。`CONV=0` 数据仍属于 BATCH=0，并按固定清单进入 train 或 test；没有因零转化率被删除。
