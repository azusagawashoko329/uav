# PT-RD w/o Top-K

四层特征各自展平后计算余弦距离，训练和测试使用同一个计算式。与正式 PT-RD 的逐层 Top-5 对照保持结构和数据划分一致。三种子各训练 DA 七场景，双 GPU 共用动态队列。

- [seed 42](../20261203_pt_rd_flatten_s42/README.md)
- [seed 43](../20261203_pt_rd_flatten_s43/README.md)
- [seed 44](../20261203_pt_rd_flatten_s44/README.md)

完成后的配对汇总和逐场景 CSV 位于本目录的 results。各 seed 的运行日志、逐帧分数、指标和权重通过上面的实验目录访问。
