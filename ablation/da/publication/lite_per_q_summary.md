# DA HAP-RD-Lite · 正式独立 Q

当前论文版本使用四组独立可学习 Q（`4×2×3`），共有 3,761,240 个可训练参数。三个副本均来自 2026-11-26 已完成实验，保留运行提交和逐帧结果。

| Seed | 正式独立 Q | 独立 Q AUC (%) | 独立 Q EER | 共享 Q 历史归档 | 共享 Q AUC (%) | 共享 Q EER |
|---:|---|---:|---:|---|---:|---:|
| 42 | [20261126_hap_rd_lite_s42](20261126_hap_rd_lite_s42/README.md) | 83.6892 | 0.203351 | [20261117_hap_rd_lite_s42_legacy](20261117_hap_rd_lite_s42_legacy/README.md) | 83.9554 | 0.200724 |
| 43 | [20261126_hap_rd_lite_s43](20261126_hap_rd_lite_s43/README.md) | 83.8832 | 0.199860 | [20261117_hap_rd_lite_s43_legacy](20261117_hap_rd_lite_s43_legacy/README.md) | 83.9961 | 0.200240 |
| 44 | [20261126_hap_rd_lite_s44](20261126_hap_rd_lite_s44/README.md) | 84.2778 | 0.196056 | [20261117_hap_rd_lite_s44_legacy](20261117_hap_rd_lite_s44_legacy/README.md) | 84.2750 | 0.197759 |
| 均值 ± 样本 SD | | 83.9501 ± 0.3000 | 0.199755 ± 0.003649 | | 84.0755 ± 0.1740 | 0.199574 ± 0.001591 |

每个 seed 的指标为 DA 七场景等权宏平均。每个正式副本含 7 个最终 checkpoint、7 个断点 checkpoint 与 7 份逐帧评分。共享 Q 的运行日志和历史统计继续引用当时的实验 ID，文件查找见 [迁移表](../../../docs/MIGRATION_MAP.csv)。
