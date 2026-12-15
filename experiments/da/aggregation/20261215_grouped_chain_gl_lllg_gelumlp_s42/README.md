# DA · gl_lllg_gelumlp · Grouped · seed 42

检验分组时序训练后原结构的相对表现。与[原单帧结果](../20261215_temporal_chain_gl_lllg_gelumlp_s42/results/summary.json)对照，使用[HAP-RD Grouped](../20261215_temporal_joint_grouped_s42/README.md)相同的中心帧顺序和更新次数。学生、瓶颈和四个系数从头联合优化。第 1 至 12 层每连续三层共用一个系数，保留原聚合参数 α=0.5。仅第 30 轮用训练系数的 native 为主结果，single 和 fixed 用作同权重读出对照。见[比较方案](../../../../docs/DA_GROUPED_CHAIN_SEED42.md)。

每段视频按数字帧号排序，缺侧复制中心帧。冻结教师第 12 层在邻帧的 3×3 窗内按余弦相似度匹配，融合逐层 1−cos 差异图后取 Top-5。测试同名 .npy 中 1 表示异常，分数越高越异常。场景内合并全部测试帧，计算 AUC×100 和离散 EER（取 |1−TPR−FPR| 最小处的 FPR），七场景等权。仅 DA seed 42，离线使用后一帧，原单帧训练批次不同。状态和结果指针见 [record.json](record.json)。
