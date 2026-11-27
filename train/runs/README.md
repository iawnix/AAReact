# 模型与超参数结果

`baseline/` 保存已完成实验的 models、hyper、config 和 inputs，配套使用以复现原结果。

`DataSet/` 保存当前实验：

```text
hyper/<参考划分>/<搜索方法>/logs/              BestParams 与指标
hyper/<参考划分>/<搜索方法>/study/<目标>/     Optuna 过程与最佳参数
models/<目标>/hyper_<参考划分>/search_<方法>/<划分>/
```

模型和输入矩阵体积较大，本地保留，不自动进入 Git；指标、图表、文档和分析程序可纳入版本管理。
