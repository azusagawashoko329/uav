# Drone-Anomaly 测试集热力图

PT-RD、HAP-RD 和四组独立 Q 的 HAP-RD-Lite 各覆盖 DA 七个场景。逐模型、逐场景从 seed 42、43、44 中选正式测试 AUC 最高的 checkpoint，AUC 完全相同时选较小 seed。选用的 checkpoint、AUC、JPG 数和色阶记录见 [DA 输出索引](da_index.csv)。

输出路径为 `da/<模型>/<场景>/<序列>/<测试视频>/<原帧名>.jpg`。例如 `da/PT-RD/Highway/sequence1/01/166.jpg` 对应原始数据的 `Highway/sequence1/test/01/166.jpg`。渲染程序只遍历各场景的 test 目录。

所有模型沿用 [旧版 RD 脚本](../experiments/da/appearance/20260611_rd_baseline/scripts/visualize_appearance.py) 的同一套显示设置。先用场景全部测试帧的原始逐 patch 误差计算 p96/p99.8 色阶，再对 16×16 误差图做 3×3 高斯平滑，按色阶归一化并将低于 0.12 的值置零。上采样并平滑边界后，使用 JET 色表与 `0.65 × 热值^1.8` 透明度叠图。色阶的计算规则和渲染参数对所有模型固定。实际端点由各自的测试误差分布决定。并排图可比较热点的空间位置、范围和相对强度。

[正式色阶下的同帧对照](preview/rd_heatmap_same_frames.jpg)由已经留存的 RD 视频和三种模型的预览图组成。原手选清单尚无可核实的副本。[Highway 试跑](preview/rd_heatmap_review_highway.jpg) 和 [Railway 试跑](preview/rd_heatmap_review_railway.jpg) 包含全部对照帧，正式输出采用标为 legacy 的列。三种模型都在 Highway 第 166 帧和 Railway 第 497 帧标出与旧图相近的热点。平滑后再计算分位数会扩大部分区域的热点，在 Highway 第 300 帧的正常对照中也使边缘出现红色，因此采用原版色阶。Highway sequence2 第 774 帧有异常标签，但保留了原图和新图中较低的视觉响应。

[实验导航](../experiments/INDEX.md) 中各实验的 scripts/render.py 调用 [共享渲染实现](../scripts/render_da_heatmaps.py)。参数记录在 config.json，运行命令、源码提交和指标记录在 record.json。原始产物按模型和种子存放在各实验的 visualizations 目录。[导出脚本](../scripts/export_da_heatmaps.py) 校验测试帧范围、文件名、视频级大小和 SHA-256 后，在上面的路径建立 JPG 硬链接。实验记录、指标和校验清单由 Git 跟踪，大图留存本地。
