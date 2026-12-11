# DA 七场景合训 · HAP-RD · seed 42

将 Drone-Anomaly 七场景的官方正常训练帧合为一个数据加载器，全局随机打乱并训练单份 HAP-RD 权重。从头训练 30 轮，使用 RTX 5880 Ada。模型构造、DINOv3 冻结教师、256×256 输入、batch 64、AdamW、OneCycleLR 及 `publication_match` 沿用正式 DA 实验。训练按批丢弃余数，每轮 806 步，共 24,180 次更新。每 10 轮保留检查点，其余轮保留最近可恢复权重。 [历史分场景 HAP-RD](../../../../ablation/da/publication/20261117_hap_rd_s42/config.json)

Dinomaly2 的 DA 主表采用七场景合训，并对场景分别算指标后等权平均。公开通用 2D 入口也把训练集连接为一个打乱的加载器，并用同一模型遍历各类别测试集。论文另列混合推理表，覆盖 MVTec-AD 和 VisA。DA 的 Dinomaly2-B 主表为 I-AUROC 84.8%、I-AP 67.0%、I-F1 73.6%，训练 10,000 步、batch 16。 [Dinomaly2 v3，表 1、表 13 与第 4 节](https://arxiv.org/html/2510.17611v3) · [Dinomaly2 通用 2D 入口](https://github.com/guojiajeremy/Dinomaly2/blob/main/dinomaly_2D.py)

本地清单合计 51,635 张正常训练帧，测试 19,724 张正常帧和 16,119 张异常帧，数量和论文表 1 一致。配置冻结每场景清单指纹，测试标签来自各视频配套 NPY，1 表示异常。评测只用第 30 轮同一份权重，按场景汇总各视频原始逐帧 `match` 分数，分别计算 AUROC、AP、F1-max 与 EER，再对七场景做等权平均。全部测试帧合算的指标作为补充诊断。分数越大越异常。

独立运行入口见 [run_pooled.py](scripts/run_pooled.py)。产物为 `results/summary.json`、`results/scores.csv`、运行日志和本地权重，逐帧 CSV 保留场景和视频标识。
