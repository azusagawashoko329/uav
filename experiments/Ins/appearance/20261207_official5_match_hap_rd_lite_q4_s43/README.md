# HAP-RD-Lite · InsPLAD · seed 43

评估正式模型在无人机单图外观异常检测上的表现，沿用冻结 DINOv3 和正式 match 评分。五种设备各自初始化与训练，训练集为经过同源核对的正常裁剪图。

统一训练 200 epoch，batch 64，输入 256×256，AdamW 和 OneCycleLR。每 10 轮保存模型、优化器、学习率计划及随机状态。固定第 200 轮在完整测试集逐图评分。分数越大表示越异常，用缺陷类别二值标签计算逐设备 AUROC 和 EER，再对五类等权平均。

[共享协议和划分限制](../../README.md) · [固定配置](config.json) · [运行记录](record.json)
