# Drone-Anomaly 论文可视化

## 定量图与编辑数据

`da/<模型>/<图表类型>/` 保存各模型自己的图与数据。`da/comparison/` 保存使用同一批测试帧的三模型对照。论文版 Lite 使用四组独立 Q。图表以英文标注，曲线和文字保存为矢量 PDF，主要图附可编辑 SVG。带原帧预览的时间轴内嵌缩略 RGB 图像。

| 图表类型 | 论文对照入口 | 绘图数据 |
|---|---|---|
| 帧级异常分数 | [主文拼图](da/comparison/frame_scores/paper_panels.pdf)、[案例目录](da/comparison/frame_scores) | [入选片段](da/comparison/frame_scores/cases.csv)、[插图帧键](da/comparison/frame_scores/illustrated_frames.csv)、每片段同名 CSV |
| 正常与异常分数分布 | [对照 PDF](da/comparison/score_distribution/paper_panels.pdf) | [绘图分箱](da/comparison/score_distribution/paper_panels.csv)、各模型七场景 `score_distribution/test_scores.csv` |
| ROC | [DA 宏平均 PDF](da/comparison/roc/macro.pdf) | [宏平均坐标](da/comparison/roc/macro.csv)、各模型 `roc/scenes.csv` 的逐场景、逐种子 ROC 点 |
| AUC–Params | [三模型对照 PDF](da/comparison/auc_params/auc_params.pdf) | [逐种子 AUC/EER 与可训练参数](da/comparison/auc_params/points.csv) |

帧级曲线复用三个种子 42、43、44 的原始分数，线为均值，阴影为样本标准差。各方法用独立的分数纵轴，粉色背景对应帧级异常标签。先按二值标签找有正常帧上下文的连续异常片段，再用九组方法与种子的片段 AUC 中位数筛选清晰案例。保留每场景一个示例、额外清晰案例，以及分离度低和方法差异大的示例。片段 AUC 用于选例，正式 AUC 采用全部测试帧。原帧路径相对于 Drone-Anomaly 数据根。

时间轴主文拼图选用 Farmland `case_03`、Highway `case_04` 和 Crossroads `case_11`。各片段也有单独的三方法图、同帧 RGB 预览和逐帧 CSV，可按需要拆分排版。

分数分布在各模型、各场景内为两类使用相同分箱，每个种子按类别归一为概率密度，再等权平均三个种子。ROC 按七场景、三个种子等权平均，宏平均曲线面积与正式宏平均 AUC 一致。参数量统计可训练部分。两类全量统计的数据源、原始提交和划分指纹见 [输入索引](da/comparison/sources.csv)。

使用 [出图脚本](../scripts/plot_da_publication.py) 从现有正式评分表重建，依赖 NumPy、scikit-learn、Matplotlib（3.7 或更高版本）和 Pillow。[产物索引](da_paper_artifacts.json) 登记出图提交、文件大小和 SHA-256。

## 测试集热力图

PT-RD、HAP-RD 和四组独立 Q 的 HAP-RD-Lite 各覆盖 DA 七个场景。逐模型、逐场景从 seed 42、43、44 中选正式测试 AUC 最高的 checkpoint，AUC 完全相同时选较小 seed。选用的 checkpoint、AUC、JPG 数和色阶记录见 [DA 输出索引](da_index.csv)。

输出路径为 `da/<模型>/heatmap/<场景>/<序列>/<测试视频>/<原帧名>.jpg`。例如 `da/PT-RD/heatmap/Highway/sequence1/01/166.jpg` 对应原始数据的 `Highway/sequence1/test/01/166.jpg`。渲染程序只遍历各场景的 test 目录。

每个测试视频目录中也有一组 MP4 和 GIF，按原 JPG 的数字帧号以 15 fps 合成。例如 `da/PT-RD/heatmap/Highway/sequence1/01/Highway_s101.mp4` 和 `Highway_s101.gif` 中，`s1` 对应 `sequence1`，`01` 是测试视频编号。MP4 使用 H.264，保留 JPG 尺寸。GIF 宽度上限为 480 像素，保留全部帧并循环播放。每组文件的帧数、路径、大小和 SHA-256 见 [视频和 GIF 索引](da_media_index.csv)，生成入口见 [合成脚本](../scripts/assemble_da_heatmap_media.py)。

所有模型沿用 [旧版 RD 脚本](../experiments/da/appearance/20260611_rd_baseline/scripts/visualize_appearance.py) 的同一套显示设置。先用场景全部测试帧的原始逐 patch 误差计算 p96/p99.8 色阶，再对 16×16 误差图做 3×3 高斯平滑，按色阶归一化并将低于 0.12 的值置零。上采样并平滑边界后，使用 JET 色表与 `0.65 × 热值^1.8` 透明度叠图。色阶的计算规则和渲染参数对所有模型固定。实际端点由各自的测试误差分布决定。并排图可比较热点的空间位置、范围和相对强度。

[正式色阶下的同帧对照](preview/rd_heatmap_same_frames.jpg)由已经留存的 RD 视频和三种模型的预览图组成。原手选清单尚无可核实的副本。[Highway 试跑](preview/rd_heatmap_review_highway.jpg) 和 [Railway 试跑](preview/rd_heatmap_review_railway.jpg) 包含全部对照帧，正式输出采用标为 legacy 的列。三种模型都在 Highway 第 166 帧和 Railway 第 497 帧标出与旧图相近的热点。平滑后再计算分位数会扩大部分区域的热点，在 Highway 第 300 帧的正常对照中也使边缘出现红色，因此采用原版色阶。Highway sequence2 第 774 帧有异常标签，但保留了原图和新图中较低的视觉响应。

[实验导航](../experiments/INDEX.md) 中各实验的 scripts/render.py 调用 [共享渲染实现](../scripts/render_da_heatmaps.py)。参数记录在 config.json，运行命令、源码提交和指标记录在 record.json。原始产物按模型和种子存放在各实验的 visualizations 目录。[导出脚本](../scripts/export_da_heatmaps.py) 校验测试帧范围、文件名、视频级大小和 SHA-256 后，在上面的路径建立 JPG 硬链接。实验记录、指标和校验清单由 Git 跟踪，大图留存本地。
