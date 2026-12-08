# InsPLAD-fault 单图异常检测

PT-RD、HAP-RD、HAP-RD-Lite（四组独立 Q）使用种子 42、43、44。每个模型和种子独立训练五个官方设备类别，共 45 个类别任务。输入为单张 256×256 的部件图，教师 DINOv3 冻结。训练 200 epoch，batch 64，AdamW 和 OneCycleLR。每 10 轮保存可恢复的完整检查点，固定第 200 轮评测并保存逐图分数。

2026-12-08 起继续执行 seed 42 的 15 项任务，其中三个 Yoke Suspension 结果直接沿用。seed 43/44 已完成的结果和已写入的检查点保留。当前队列汇总为单种子五类宏平均。 [取消与续跑记录](runs/20261207T160027Z_ins_official5_fulltrain_200ep/seed42_continuation.json)

## 官方训练和测试划分

当前主实验完整使用官方的 9,006 张 train/good 训练图与 2,656 张 test 测试图。测试模型接收同样预处理的 RGB 图像。test/good 与各缺陷目录用于计算指标时生成标签。提前固定第 200 轮权重，测试集留作最终评测。

| 类别 | 官方训练 | 官方测试 |
|---|---:|---:|
| glass-insulator | 2,298 | 671 |
| lightning-rod-suspension | 462 | 167 |
| polymer-insulator-upper-shackle | 935 | 337 |
| vari-grip | 477 | 225 |
| yoke-suspension | 4,834 | 1,256 |

[官方完整划分审计](protocols/official5_fulltrain/audit.json)保留了同源或字节重复的观察记录。先前的[同源过滤尝试](protocols/20261207_official5_capture_disjoint/audit.json)采用不同训练清单，实验及中断证据按原 ID 保存。 [InsPLAD 官方协议](https://arxiv.org/html/2311.01619)

## 评分与归档

三个正式模型复用同一个 publication_match 入口。PT-RD 对四层逐 Patch 余弦距离的 Top-5 均值做层平均，HAP-RD 和 Lite 对十二层的 Top-5 均值按四组做各自的均值与最大值融合，再平均四组。训练使用 batch mean，测试保留每图原始分数。test/good 标为 0，其余官方缺陷标为 1。按类别分别计算 AUROC 和 EER，再对五类等权宏平均。本次汇总只报告 seed 42。

调度器按两块物理卡动态补位，记录子进程、日志和重试。类别任务失败时从最近的 10 轮检查点重启一次，训练配置保持一致。完整检查点保留本地，预计合计约 0.45 TB。单任务证据写在各实验的 logs、results 和 ckpt，队列状态和跨种子汇总写入 runs。

## Seed 42 结果

15 项于北京时间 2026-12-08 15:27 完成。HAP-RD 的五类宏平均 AUROC 为 82.70%，相对 PT-RD 的 80.97% 提升 1.74 个百分点，五类均有提升。HAP-RD-Lite 为 81.10%，相对 PT-RD 提升 0.13 个百分点，并在 Yoke Suspension 上取得三个模型中的最高 AUROC（74.28%）。三者的宏平均 EER 分别为 PT-RD 25.75%、HAP-RD 26.10%、HAP-RD-Lite 26.19%。当前结果只覆盖一个种子。

[逐类别指标 CSV](runs/20261207T160027Z_ins_official5_fulltrain_200ep/category_metrics.csv) · [五类宏平均与逐类指标](runs/20261207T160027Z_ins_official5_fulltrain_200ep/summary.json)

[实验导航](../INDEX.md) · [训练入口](../../scripts/insplad_publication.py) · [队列入口](../../scripts/insplad_scheduler.py)
