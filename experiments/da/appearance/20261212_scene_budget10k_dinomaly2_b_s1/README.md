# DA 七场景独立训练 · Dinomaly2-B · 10,000 步总预算

官方论文在 DA 用一份模型、batch 16、总计 10,000 次更新。本实验沿用总预算，按各场景正常训练帧数用最大余数法分配整数步数。每个场景用相同的官方 DINOv2-R 权重初始化独立模型，训练只读本场景正常帧。每个模型沿用上游的 batch 16、100 步学习率预热、余弦衰减、模型、损失与评分设置，各自跑到分配的最后一步再评测。 [Dinomaly2 论文表 1](https://arxiv.org/html/2510.17611v3)

| 场景 | 训练步数 |
|---|---:|
| Bike | 1,540 |
| Crossroads | 3,054 |
| Farmland | 1,849 |
| Highway | 1,752 |
| Railway | 233 |
| Solar | 552 |
| Vehicle | 1,020 |
| **合计** | **10,000** |

测试使用各场景官方测试帧和对应 NPY 标签，逐场景算 AUROC、AP、F1-max 和 EER，再等权平均。留存逐帧分数和各场景最终权重。预览代码缺少完整 DA 启动命令，本实验保留公开 2D 默认的 448 resize、392 crop、dropout 0.4 和 seed 1 等未披露设置。每个场景重新初始化优化器和学习率调度。上游补丁只接入 DA 数据、导出图像级原分数并在每个场景的最后一步评测。

[旧预算实验](../20261211_scene_dinomaly2_b_s1/README.md) 的单场景 10,000 步及已输出 Bike 结果作为过程记录。 [训练配置](config.json) · [上游适配补丁](scripts/upstream_da_hooks.patch)

## 结果

七个场景于北京时间 2026-12-12 07:25 训练并评测完成。最终结果为七场景宏平均 AUROC 80.44%、AP 65.08%、F1-max 69.92%、EER 21.94%。已用 35,843 条逐帧分数重算指标，帧键和标签与历史分场景 HAP-RD 实验一致。

| 场景 | Dinomaly2-B（seed 1） | HAP-RD（seed 42） | Dinomaly2-B − HAP-RD（百分点） |
|---|---:|---:|---:|
| Bike Roundabout | 94.11% | 97.67% | −3.56 |
| Crossroads | 56.02% | 59.22% | −3.20 |
| Farmland Inspection | 91.44% | 99.45% | −8.02 |
| Highway | 97.62% | 94.40% | +3.21 |
| Railway Inspection | 84.46% | 95.59% | −11.13 |
| Solar Panel Inspection | 95.92% | 89.62% | +6.30 |
| Vehicle Roundabout | 43.50% | 61.47% | −17.96 |
| **宏平均 AUROC** | **80.44%** | **85.35%** | **−4.91** |

两组使用相同的 DA 逐场景划分和指标聚合方式，各用其训练预算、模型和种子。Dinomaly2-B 在 Highway 和 Solar 高于历史 HAP-RD，在其余五个场景低于 HAP-RD。该结果对应一次总步数固定为 10,000、按训练帧数分配的分场景适配。 [指标和逐帧路径](results/summary.json) · [HAP-RD 逐场景训练](../../../../ablation/da/publication/20261117_hap_rd_s42/results/summary.json)
