# DA 七场景独立训练 · Dinomaly2-B · seed 1

检验 Dinomaly2-B 在与本项目 HAP-RD 相同的 DA 场景划分和指标口径下的表现。每个场景从同一个官方 DINOv2-R ViT-B/14 权重重新初始化模型，只使用本场景正常训练帧，测试本场景官方测试帧。七个场景的 AUROC、AP、F1-max 和 EER 等权平均。测试使用第 10,000 步结果，5,000 步输出保留作过程记录。

上游代码位于仓库同级的 `Dinomaly2`，根提交 `d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17`。适配补丁只给官方 2D 训练器接入官方 DA reader 和图像级评测函数，并导出原评测函数生成的逐帧分数。模型构造、损失、梯度裁剪和优化器使用官方实现。 [官方代码](https://github.com/guojiajeremy/Dinomaly2) · [适配补丁](scripts/upstream_da_hooks.patch)

DA 论文给出 ViT-B、batch 16、10,000 次更新和默认 392 像素模型输入。学习率按论文在 100 步预热后余弦降至峰值的 0.1 倍，沿用公开实现瓶颈首层的独立学习率。公开仓库没有发布 DA 启动命令，resize 448、crop 392、dropout 0.4、双组重建、UL/LL/CAR 和 seed 1 沿用官方通用 2D 入口默认值。每场景保持 10,000 步，合计 70,000 次更新。 [论文表 1、表 13 和第 4.1 节](https://arxiv.org/html/2510.17611v3)

训练和测试清单逐场景核对与历史 DA 实验一致。测试标签从对应视频的 NPY 读取，帧分数采用上游无分割评估的误差图、Gaussian 及 top 1% 均值。输出保留同场景原始帧号、标签、分数、训练日志、指标和两个时点的本地权重。

该次任务按每场景 10,000 步启动，于 2026-12-12 暂停。Bike 第 5,000 步的指标、逐帧分数与权重已保存。总预算匹配的续作见 [七场景总计 10,000 步](../20261212_scene_budget10k_dinomaly2_b_s1/README.md)。 [暂停记录](results/budget_pause.json)

该任务于 2026-12-12 用原进程恢复，继续每场景 10,000 步的运行。 [恢复记录](results/budget_resume.json)
