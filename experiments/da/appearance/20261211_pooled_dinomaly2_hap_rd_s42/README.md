# DA 七场景合训 · HAP-RD · seed 42

将 Drone-Anomaly 七场景的官方正常训练帧合为一个数据加载器，全局随机打乱并训练单份 HAP-RD 权重。从头训练 30 轮，使用 RTX 5880 Ada。模型构造、DINOv3 冻结教师、256×256 输入、batch 64、AdamW、OneCycleLR 及 `publication_match` 沿用正式 DA 实验。训练按批丢弃余数，每轮 806 步，共 24,180 次更新。每 10 轮保留检查点，其余轮保留最近可恢复权重。 [历史分场景 HAP-RD](../../../../ablation/da/publication/20261117_hap_rd_s42/config.json)

Dinomaly2 的 DA 主表采用七场景合训，并对场景分别算指标后等权平均。公开通用 2D 入口也把训练集连接为一个打乱的加载器，并用同一模型遍历各类别测试集。论文另列混合推理表，覆盖 MVTec-AD 和 VisA。DA 的 Dinomaly2-B 主表为 I-AUROC 84.8%、I-AP 67.0%、I-F1 73.6%，训练 10,000 步、batch 16。 [Dinomaly2 v3，表 1、表 13 与第 4 节](https://arxiv.org/html/2510.17611v3) · [Dinomaly2 通用 2D 入口](https://github.com/guojiajeremy/Dinomaly2/blob/main/dinomaly_2D.py)

本地清单合计 51,635 张正常训练帧，测试 19,724 张正常帧和 16,119 张异常帧，数量和论文表 1 一致。配置冻结每场景清单指纹，测试标签来自各视频配套 NPY，1 表示异常。评测只用第 30 轮同一份权重，按场景汇总各视频原始逐帧 `match` 分数，分别计算 AUROC、AP、F1-max 与 EER，再对七场景做等权平均。全部测试帧合算的指标作为补充诊断。分数越大越异常。

独立运行入口见 [run_pooled.py](scripts/run_pooled.py)。产物为 `results/summary.json`、`results/scores.csv`、运行日志和本地权重，逐帧 CSV 保留场景和视频标识。

## 结果

北京时间 2026-12-11 20:44 完成训练和评测。以同一份第 30 轮权重评测七个场景，宏平均 AUROC 为 77.20%，AP 为 50.75%，F1-max 为 57.19%。从 35,843 条逐帧分数重算指标，帧键和标签均与旧的分场景实验一致。

| 场景 | 分场景训练 AUROC | 七场景合训 AUROC | 差值（百分点） |
|---|---:|---:|---:|
| Bike Roundabout | 97.67% | 93.54% | −4.12 |
| Crossroads | 59.22% | 46.94% | −12.28 |
| Farmland Inspection | 99.45% | 84.46% | −14.99 |
| Highway | 94.40% | 94.66% | +0.25 |
| Railway Inspection | 95.59% | 84.41% | −11.18 |
| Solar Panel Inspection | 89.62% | 84.96% | −4.66 |
| Vehicle Roundabout | 61.47% | 51.41% | −10.06 |
| **七场景宏平均** | **85.35%** | **77.20%** | **−8.15** |

在 seed 42 和当前训练设置下，七场景合训的 HAP-RD 低于其分场景版本，也低于 Dinomaly2-B 同项公开的 84.8%。全部测试帧合算的补充 AUROC 为 47.81%。这项指标受场景间分数偏移影响，与主表的七场景等权宏平均具有不同的聚合口径。 [分场景结果](../../../../ablation/da/publication/20261117_hap_rd_s42/results/summary.json) · [Dinomaly2 v3 表 13](https://arxiv.org/html/2510.17611v3)

[逐帧 CSV](results/scores.csv) · [最终指标 JSON](results/summary.json)
