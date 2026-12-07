# HAP-RD-Lite · InsPLAD 官方完整划分 · seed 42

在官方五类设备上分别训练。每类直接使用完整 train/good，测试沿用完整 test。模型以原有的冻结 DINOv3 和 publication_match 为准，训练使用 batch mean，测试保留每图原始异常分数。同图评分函数适用于所有测试子目录，good 或缺陷目录只用于指标的二值标签。

训练 200 epoch，输入 256×256，batch 64，AdamW 加 OneCycleLR。每 10 轮保存完整检查点。固定第 200 轮权重做最终测试，同类图像计算 AUROC 和 EER，五类等权宏平均。

[跨类别协议](../../README.md) · [配置](config.json) · [运行记录](record.json)
