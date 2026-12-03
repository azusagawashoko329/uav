# PT-RD w/o Top-K · DA · seed 43

与同 seed 的 PT-RD 正式结果配对，检验局部 Top-5 蒸馏与评分的联合贡献。唯一变化是把每个匹配层的 `256 × 768` 特征图展平为长度 196,608 的向量，计算一次教师与学生的 `1 − cosine`，再平均四个匹配层。训练对正常帧的分数取 batch mean，测试保留逐帧分数。分数越大表示越异常。

PT-RD 的冻结 DINOv3 教师、四个 taps、12 个标准 Global blocks、四个独立重建头、768 学生宽度、512 瓶颈中间宽度、64 代码宽度及 89,079,104 个可训练参数均按正式配置。七个 DA 场景分别从头训练 30 epoch，batch 64，256×256，AdamW 和 OneCycleLR。

沿用正式数据划分与原始帧标签。场景内拼接全部测试视频后计算帧级 AUC 和离散 ROC EER，再对七场景等权宏平均。论文对照在 seed 42、43、44 上统计均值、样本标准差及同 seed 配对差值。

[公开结果入口](../../../../ablation/da/publication/20261203_pt_rd_flatten_s43) · [正式同 seed 基线](../../../../ablation/da/publication/20261117_pt_rd_s43)
