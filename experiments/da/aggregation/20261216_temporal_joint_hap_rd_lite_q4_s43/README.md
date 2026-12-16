# DA · hap_rd_lite_q4 · seed 43

复现阶段二的 hap_rd_lite_q4，联合学习四个深度组的时序系数。与[hap_rd_lite_q4 单帧历史记录](../../../../ablation/da/publication/20261126_hap_rd_lite_s43/record.json)和 seed 42 比较。学生与瓶颈从头训练，冻结教师，使用同视频内三帧的局部匹配差异图，缺邻帧用中心复制。在逐层 Top-5 前融合。每场景第 30 轮评测，native 是训练时的设置，single、fixed 是同权重读出对照。

使用七场景 test 同名 .npy 的全帧二值标签，1 为异常，分数越高越异常。场景内合并视频计算 AUC×100 和离散 EER（取 |1−TPR−FPR| 最小处的 FPR），七场景等权。使用下一帧。两卡调度可能引入浮点差异。见[实验方案](../../../../docs/DA_TEMPORAL_SEED43.md)和[运行记录](record.json)。
