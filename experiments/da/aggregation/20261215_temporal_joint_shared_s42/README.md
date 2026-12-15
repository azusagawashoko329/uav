# DA shared · seed 42

HAP-RD 从头训练，所有层共享一个可学习系数。与相同中心帧顺序的其他对照比较。四组模型各自更新，复用冻结教师。按 16 帧切块打乱，按实际视频查询邻帧，两次 32 个中心帧梯度累积。仅测试第 30 轮，single 为单帧读出，fixed 为 0.2，native 为训练系数。详见[推导与预定对照](../../../../docs/DA_TEMPORAL_GRADIENT.md)。

来源或对照为 `ablation/da/publication/20261117_hap_rd_s42`。每段视频按帧名数字排序，只匹配视频内相邻帧。教师第 12 层每个 Patch 在邻帧 3×3 区域按余弦取最大，相同对应关系用于所有层。缺失邻帧由中心帧代替。每层师生 1−cos 差异聚合后取 Top-5 均值，再按原结构聚合。test 下同名 .npy 的 1 为异常，分数越高越异常。全帧纳入，场景内拼接计算 AUC×100 和离散 FPR[argmin |1−TPR−FPR|]，七场景等权平均。仅 DA seed 42，离线使用后一帧。命令与环境见 record.json。

## 结果

七场景均已完成。按训练系数测试的宏平均 AUC 为 85.4532%，EER 为 19.4280%。见[逐场景和三种评分](results/summary.json)及[四组配对分析](../../../../docs/DA_TEMPORAL_JOINT_SEED42.md)。
