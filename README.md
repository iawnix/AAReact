# AAReact

> **面向不对称氢化反应的立体选择性（$\Delta\Delta G^\ddagger$ / $\text{ee}$）机器学习建模、多模态分子表征与可解释性分析框架**

`Python 3.12` · `478 反应记录` · `4 类多模态描述符 × 15 组合` · `405 模型全量基准` · `Optuna + SHAP`

<p align="center">
  <img src="assets/toc.svg" alt="AAReact Conceptual TOC" width="100%" />
</p>

---

## 目录

- [项目简介](#项目简介)
- [数据集与物理量约定](#数据集与物理量约定)
- [特征工程、建模与评价边界](#特征工程建模与评价边界)
- [关键结果与可解释性](#关键结果与可解释性)
- [项目结构与配置管理](#项目结构与配置管理)
- [快速开始与完整执行流程](#快速开始与完整执行流程)
- [子目录文档](#子目录文档)

---

## 项目简介

**AAReact** 针对手性过渡金属催化剂（Ru / Rh / Ir / Co / Ni 配合物）催化的 $\alpha,\beta$-不饱和羧酸不对称氢化反应，构建了端到端、配置驱动、完全可复现的机器学习工作流，用于预测反应对映选择性自由能差 **DDG（$\Delta\Delta G^\ddagger$，kcal/mol）** 与对映体过量值 **EE（$\text{ee}$）**。

核心设计原则：

- **单一权威数据源**：全项目只维护 `DataSet/` 一套 478 条清洗数据与 87 个三维分子结构，避免多版本目录漂移。
- **配置集中驱动**：由 [`config/active_experiment.toml`](config/active_experiment.toml) 统一管理目标、划分、描述符、模型、超参搜索、主模型身份与输出路径，支持 `ACTIVE_CONFIG` 实验隔离。
- **严格的训练/外推隔离**：`BATCH=0`（408 条）用于固定多划分训练与测试，`BATCH=1`（70 条、7 种未见底物）仅用于额外预测，不进入训练、特征筛选或调参。
- **可复现与可解释**：完整基准 405 个模型已逐一核验（测试 RMSE 最大差异 $< 10^{-15}$），并内置主模型回归诊断、符号准确率（*R*/*S* 构型判断）与 SHAP 分子角色/描述符来源归因。

---

## 数据集与物理量约定

### 1. 批次划分与分子覆盖

| 数据批次 | 条数 | 底物范围 | 用途 | DDG 状态 | CONV 状态 |
|---|---:|---|---|---|---|
| `BATCH=0` | 408 | `REA-1` ~ `REA-4`（各 102 条） | 划分 `train`/`test`，用于特征筛选、调参与训练 | 实测（`measured`） | 实测（含 `CONV=0`） |
| `BATCH=1` | 70 | `REA-11, 13, 14, 16, 17, 18, 19`（各 10 条） | `extra` 新底物外推预测，不参与训练或调参 | 由 EE 与温度换算（`derived_from_EE`） | 缺失（`missing`） |

- **分子结构库（`DataSet/sdf/`）**：共 87 个三维 SDF 结构，涵盖 **60 种催化剂（`CAT`）**、**11 种底物（`REA`）**、**8 种溶剂（`SOL`）** 以及 4 组基准产物对（`PRO_R` / `PRO_S`）。
- **反应条件与目标范围**：温度 `TEMP` 为 `40–60 °C`，压力 `PRESSURE` 为 `5–100`；`DDG` 范围为 `-2.77` 至 `+2.20 kcal/mol`，`EE` 范围为 `-0.97` 至 `+0.93`。

### 2. $\Delta\Delta G^\ddagger$ 与 $\text{ee}$ 换算约定

模型默认预测目标为 **DDG**（同时支持 `EE`）。原始 $\text{ee}$ 定义为 $(R - S)/(R + S)$，数据集采用如下热力学换算关系（$R = 0.001987\ \text{kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$）：

$$\Delta\Delta G^\ddagger = \Delta G_S^\ddagger - \Delta G_R^\ddagger = R\,(T + 273.15)\ln\frac{1+\text{ee}}{1-\text{ee}} = 2R\,(T + 273.15)\operatorname{atanh}(\text{ee})$$

$$\text{ee} = \tanh\left(\frac{\Delta\Delta G^\ddagger}{2R\,(T + 273.15)}\right)$$

正值 `DDG` / `EE` 对应 **R-型为主**，负值对应 **S-型为主**；全表 478 条记录公式核验无反向符号冲突。

### 3. 固定数据划分

当前配置使用 **3 个随机种子（`1, 12, 42`）× 3 个测试集比例（`0.15, 0.2, 0.3`）= 9 个固定划分**（`DATA_ID` 清单固化在 `DataSet/splits/`，重建数据时自动校验，防止测试集漂移）：

- **主划分 / 参考划分**：`seed=1, test_size=0.2`（`326 train` / `82 test`），同时共享全部 `70` 条 `BATCH=1` 作为 `extra`。

---

## 特征工程、建模与评价边界

### 1. 多模态描述符与特征筛选

针对催化剂、底物和溶剂提取 4 类互补的分子描述符，排列组合为全部 **15 种非空描述符组合**，并始终拼接反应条件（`TEMP`、`PRESSURE`）：

| 描述符类别 | 物理含义 | 训练集筛选上限 |
|---|---|---|
| `RDKit` | 2D 拓扑、电子拓扑状态（EState）、表面积（VSA）与理化性质 | 最多保留 `256` 维 |
| `xTB` | GFN2-xTB 半经验量子化学电子结构与轨道特征 | 保留全部有效特征 |
| `SOAP` | 3D 原子密度平滑重叠（Smooth Overlap of Atomic Positions） | 最多保留 `256` 维 |
| `ACSF` | 3D 原子中心对称函数（径向与角向局部几何环境） | 最多保留 `128` 维 |
| `Condition` | 反应温度 `TEMP` 与压力 `PRESSURE` | 始终全部保留 |

每个划分仅在 `train` 上去除无效值与常量特征（`zero_std_atol = 1e-8`）并拟合筛选器，`test` 与 `extra` 严格复用同一筛选器；15 种组合复用对应单类筛选结果。

### 2. 模型与超参数优化

- **3 类树集成模型**：`XGBoost (xgb)`、`LightGBM (lgb)`、`Random Forest (rf)`。
- **搜索策略**：仅在参考划分（`seed=1, test_size=0.2`）的 `train` 上执行 **5 折交叉验证**，默认采用 **Optuna（400 次试验，20 次热身，`objective_std_penalty = 0.1`）**，亦可在配置中切换为 `grid` 搜索；所得最优超参应用于全部 9 个划分训练。
- **主模型显式锁定**：`primary = XGBoost + rdkit_xtb_acsf`（`seed=1, test_size=0.2`），不因单次试跑自动按测试分数覆盖主模型身份。

### 3. 评价边界说明

> **方法学透明度**：现有流程先在外层 `train` 上完成特征筛选，再在筛选后的特征矩阵上执行 5 折 CV。因此 CV 并非“每折内部重新筛选”的嵌套交叉验证，CV 分数可能略偏乐观；`test` 与 `extra` 全程不参与筛选。为保证与已完成基准结果严格一致，目录重构保留了该算法流程。

---

## 关键结果与可解释性

### 1. 已保存的两套实验结果

| 目录位置 | 说明 | 规模与状态 |
|---|---|---|
| `train/runs/baseline/` & `train/analysis/baseline/` | 已完成的完整基准实验及对应 `BATCH=0` 输入快照 | **405 个模型**（`3 模型 × 15 描述符 × 9 划分`），45 组超参；`verification.json` 复核通过（测试 RMSE 最大差异 `1.39e-16 < 1e-15`） |
| `train/runs/DataSet/`、`train/analysis/DataSet/` & `train/predictions/DataSet/` | 当前重算特征下的流程验证结果 | 完成 `XGB@RDKit+xTB+ACSF` 400 次搜索、9 划分训练、主模型分析与 70 条 `BATCH=1` 外推预测（**非**新一轮完整 405 模型对比） |

> 注：xTB 重新计算会引入微小浮点数值差异，因此复核 `baseline` 的 405 个模型必须使用其配套输入快照（`train/runs/baseline/inputs/`），不可直接替换为新计算的特征矩阵。

### 2. 主模型与基准指标摘要（目标：`DDG`，单位：`kcal/mol`）

| 实验 / 模型 | 划分范围 | Test RMSE | Test MAE | Test $R^2$ | 非零符号准确率（*R*/*S*） |
|---|---|---:|---:|---:|---:|
| **Baseline 主模型** `XGB@RDKit+xTB+ACSF`（443 维） | 主划分 `seed=1, test=0.2`（82 条） | **0.2184** | **0.1514** | **0.9427** | **88.7%**（63/71） |
| Baseline `XGB@RDKit+xTB+ACSF`（9 划分均值 ± 标准差） | 9 划分（3 seed × 3 test_size） | 0.3030 ± 0.1193 | 0.1815 ± 0.0473 | 0.8661 ± 0.1111 | — |
| Baseline `RF@RDKit+SOAP`（9 划分均值最佳） | 9 划分（3 seed × 3 test_size） | 0.3024 ± 0.0754 | 0.1758 ± 0.0329 | 0.8772 ± 0.0675 | — |
| 当前流程试跑 `XGB@RDKit+xTB+ACSF` | 主划分 `seed=1, test=0.2`（82 条） | 0.2121 | — | 0.9459 | 91.5%（65/71） |
| 当前流程 `BATCH=1` 外推预测（7 种未见底物） | `extra`（70 条） | **0.2939** | **0.1997** | **0.8338** | 输出 `pred_ddg` & `pred_ee` |

### 3. SHAP 物理可解释性（Baseline 主模型）

- **按分子角色/条件归因**：催化剂特征占比 **70.4%**（主导手性诱导）> 底物特征 **17.9%** > 氢气压力 **8.1%** > 溶剂特征 **3.2%** > 温度 **0.4%**。
- **按描述符来源归因**：`RDKit` **65.5%** > `xTB` **14.1%** > `ACSF` **11.9%** > `Condition` **8.5%**。
- **关键特征（Top SHAP）**：`CAT_SlogP_VSA6`、`PRESSURE`、`CAT_VSA_EState6`、`REA_BCUT2D_MWHI`、`REA_MaxAbsEStateIndex`、`CAT_ACSF8`、`CAT_XTB17`。

<details>
<summary>点击展开基准主模型回归图与 SHAP 归因图（来自 <code>train/analysis/baseline/</code>）</summary>

| 主模型回归对照（Train / Test） | SHAP 角色与描述符来源归因 |
| :---: | :---: |
| ![Parity Plot](train/analysis/baseline/primary_model/selected_model_train_test_regression.png) | ![SHAP Contribution](train/analysis/baseline/primary_model/selected_model_shap_contribution_summary.png) |

</details>

---

## 项目结构与配置管理

```text
AAReact/
├── assets/
│   └── toc.svg                    # 项目总体流程图（TOC）
├── DataSet/                       # 唯一权威数据集与特征生成（详见 DataSet/README.md）
│   ├── raw/                       # 原始输入 CSV
│   ├── data/                      # 清洗主表 full_data_478.csv、结构映射、质量报告
│   ├── sdf/                       # 按 CAT / SOL / REA / PRO_R / PRO_S 整理的 87 个 3D 结构
│   ├── splits/                    # 固定 train/test/extra 的 DATA_ID 清单（baseline.json / catalog.json）
│   ├── manifests/                 # SDF 与数据清单
│   ├── scripts/                   # 清洗、特征变换、组合与校验脚本
│   ├── 2_raw_features/            # 计算得到的原始分子描述符（本地生成，不入库）
│   └── 3_data_for_train/          # 按 目标 / 划分 / 描述符组合 组织的训练矩阵（本地生成）
├── config/                        # 实验总配置与自动生成 TOML（详见 config/README.md）
│   ├── active_experiment.toml     # 实验唯一总配置入口
│   ├── hyper_space/               # DDG、EE 实际超参搜索空间
│   ├── generated/                 # 自动生成的 hyper/train TOML（勿手工维护）
│   └── scripts/                   # 配置读取与 TOML 生成程序
├── train/                         # 调参、训练、评估与预测（详见 train/README.md）
│   ├── runs/                      # 模型、超参结果与输入快照（baseline/ 与 DataSet/）
│   ├── analysis/                  # 指标表、回归对照、SHAP 与可视化图
│   ├── predictions/               # BATCH=1 extra 预测结果（含 DDG 与换算 EE）
│   ├── logs/                      # 运行日志
│   └── script/                    # 指标绘图、模型筛选表、SHAP 分析、新数据预测与基准复核
├── src/                           # 核心算法：分子特征计算、模型训练与推理代码
└── Paper/                         # 论文相关图件
```

### 实验隔离与配置切换

所有脚本默认读取 `config/active_experiment.toml`。修改配置后需重新生成对应 TOML 文件（`config/generated/` 不宜手工编辑）。若需开展独立实验而不覆盖已有结果，可复制配置文件、修改 `[paths]` 输出目录，并通过环境变量指定：

```bash
ACTIVE_CONFIG=/绝对路径/my_experiment.toml bash train/1_train_ml_model.sh
```

---

## 快速开始与完整执行流程

在**项目根目录**按以下顺序执行；脚本默认使用已有 Python 3.12 环境，也可通过 `PYTHON=/path/to/python` 指定解释器：

```bash
# 1. 数据清洗与结构/划分清单校验
python DataSet/scripts/prepare_data.py

# 2. 计算原始分子描述符（若已有 2_raw_features/ 可跳过）并构建 9 划分 × 15 组合训练矩阵
bash DataSet/1_build_raw_features.sh
bash DataSet/2_build_ml_datasets.sh

# 3. 生成超参搜索配置并执行 Optuna 5 折 CV 搜索
bash config/1_generate_hyper_tomls.sh
bash train/0_run_hyper_search.sh

# 4. 根据最优超参生成训练配置并训练多划分模型
bash config/2_generate_train_tomls.sh
bash train/1_train_ml_model.sh

# 5. 汇总指标、绘制分析图并输出模型选择表
bash train/2_extract_train_model_metric.sh
bash train/3_plot_train_metrics.sh
bash train/4_show_model_selection_table.sh

# 6. 主模型对 BATCH=1 新底物预测及 SHAP 深度分析
bash train/5_predict_new_data.sh
bash train/7_analyze_selected_model.sh
```

### 常用快捷选项

- **单组合快速验证**（完整 45 组超参搜索较耗时，可在搜索、配置生成、训练入口前加过滤变量）：
  ```bash
  MODEL_FILTER=xgb DESCRIPTOR_FILTER=rdkit_xtb_acsf bash train/0_run_hyper_search.sh
  MODEL_FILTER=xgb DESCRIPTOR_FILTER=rdkit_xtb_acsf bash config/2_generate_train_tomls.sh
  MODEL_FILTER=xgb DESCRIPTOR_FILTER=rdkit_xtb_acsf bash train/1_train_ml_model.sh
  ```
- **复核 405 个基准模型数值一致性**：
  ```bash
  python train/script/verify_baseline.py
  ```
- **日志指标提取**：`train/2_extract_train_model_metric.sh` 默认读取当前日志目录下最近一次训练日志，也支持显式传入日志路径。

---

## 子目录文档

- 数据集详情与清洗规则：[`DataSet/README.md`](DataSet/README.md)
- 配置文件层级与字段说明：[`config/README.md`](config/README.md)
- 训练产物、基准复核与预测说明：[`train/README.md`](train/README.md)
