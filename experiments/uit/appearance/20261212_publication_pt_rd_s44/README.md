# UIT-ADrone PT-RD · seed 44

补齐正式 PT-RD 的种子对照。沿用 seed 42 的 V0（12 block、4 个 teacher tap、hidden 512、89,079,104 个可训练参数）、DINOv3 冻结教师、256×256、45 轮、batch 64 和 AdamW + OneCycleLR。每 10 轮及第 45 轮保存阶段权重，另保存最终权重。 [Seed 42 基准](../20261104_variant_matrix_v0_rd_s12_t4_h512_s42/results/summary.md)

沿用同一 UIT 官方划分及其已记录的训练帧与测试完整视频重叠，固定划分指纹。测试使用第 45 轮，逐帧计算四个 tap 的 Top-5 余弦误差均值。将全部测试视频的分数与配对 NPY 帧标签合并计算一次全局 AUROC 与 EER。分数越高越异常。逐帧 CSV 和权重在本地实验目录留存，指标、日志和产物索引随 Git 归档。

两张物理卡按剩余显存动态领任务，每张卡本队列最多运行一个种子。 [配置](config.json) · [队列入口](../../../../scripts/uit_resource_scheduler.py)

[三种子评测汇总](../20261212_publication_pt_rd_s43/results/three_seed_summary.md)
