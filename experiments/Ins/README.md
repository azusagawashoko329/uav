# InsPLAD-fault 单图异常检测

PT-RD、HAP-RD、HAP-RD-Lite（四组独立 Q）使用种子 42、43、44。每个模型和种子独立训练五个官方设备类别，共 45 个类别任务。输入为单张 256×256 的部件图，教师 DINOv3 冻结。训练 200 epoch，batch 64，AdamW 和 OneCycleLR。每 10 轮保存可恢复的完整检查点，固定第 200 轮评测并保存逐图分数。

## 划分和数据泄漏检查

从原始 train/good 中排除与本类测试图共享源照片标识或 SHA-256 的裁剪，完整保留官方 2,656 张测试图。源照片标识取文件名中相机编号及之前的拍摄标识，保留原文件名的括号编号。每类模型只从该类的过滤训练清单学习。测试目录及测试标签在第 200 轮权重固定后才用于评分，测试阶段保持评估模式。原始包未提供可核实的杆塔或航线 ID。

| 类别 | 官方训练 | 过滤后训练 | 完整测试 |
|---|---:|---:|---:|
| glass-insulator | 2,298 | 2,229 | 671 |
| lightning-rod-suspension | 462 | 462 | 167 |
| polymer-insulator-upper-shackle | 935 | 935 | 337 |
| vari-grip | 477 | 391 | 225 |
| yoke-suspension | 4,834 | 3,393 | 1,256 |

[划分审计](protocols/20261207_official5_capture_disjoint/audit.json)及同目录 CSV 登记了每个训练、测试和排除样本。比较已发表结果时，应注明训练集经过同源过滤。 [InsPLAD 官方协议](https://arxiv.org/html/2311.01619)

## 评分与归档

三个正式模型复用同一个 publication_match 入口。PT-RD 对四层逐 Patch 余弦距离的 Top-5 均值做层平均，HAP-RD 和 Lite 对十二层的 Top-5 均值按四组做各自的均值与最大值融合，再平均四组。训练使用 batch mean，测试保留每图原始分数。test/good 标为 0，其余官方缺陷标为 1。按类别分别计算 AUROC 和 EER，再对五类等权宏平均，最后报告三种子均值与样本标准差。

调度器按两块物理卡动态补位，记录子进程、日志和重试。类别任务失败时从最近的 10 轮检查点重启一次，训练配置保持一致。完整检查点保留本地，预计合计约 0.45 TB。单任务证据写在各实验的 logs、results 和 ckpt，队列状态和跨种子汇总写入 runs。

[实验导航](../INDEX.md) · [训练入口](../../scripts/insplad_publication.py) · [队列入口](../../scripts/insplad_scheduler.py)
