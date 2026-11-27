# 运行日志

`baseline/` 保存基准运行日志；`DataSet/` 保存当前运行日志。训练入口会逐条记录目标、划分、模型和描述符。

`train/2_extract_train_model_metric.sh` 默认提取当前目录下最近一次训练日志；也可传入日志路径和输出 CSV 路径，避免不同运行的结果混淆。
