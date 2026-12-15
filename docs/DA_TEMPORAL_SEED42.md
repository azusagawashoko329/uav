# DA 局部时序聚合实验 · seed 42

## 已训练模型的配对评分

**14 种结构的七场景宏平均 AUC 排名全部保持。** 同一套单帧权重下，增加 Top-5 前的跨帧局部差异聚合，AUC 提高 0.1917 至 0.2961 个百分点。EER 均下降，部分相对名次发生变化。这里检验的是评分方式，不涉及重新训练。单种子不能说明变化超出训练随机性。

每行基于 22 段测试视频、35,843 帧，全部按视频内数字帧号配对，逐帧核对历史清单和标签。冻结教师第 12 层在 3×3 范围查找相邻帧对应 Patch，各层在选择 Top-5 之前融合局部重建差异。前后各占 0.1，中心占 0.8，缺失一侧的权重归中心。每个场景内合并视频计算指标，再七场景等权平均。AUC、EER 单位均为 %，差值为百分点。原始分数为同次推理重算值，逐帧绝对误差均小于 0.001。不同浮点执行路径会造成少量并列分数和离散 EER 差异。链接包含各场景及历史指标。

| 结构 | 单帧 AUC ↑ | 时序 AUC ↑ | Δ AUC | 单帧 EER ↓ | 时序 EER ↓ |
|---|---:|---:|---:|---:|---:|
| [PT-RD](../experiments/da/aggregation/20261215_temporal_chain_pt_rd_s42/results/summary.json) | 84.7916 | 85.0368 | +0.2452 | 20.2815 | 20.1749 |
| [B](../experiments/da/aggregation/20261215_temporal_chain_b_ablation_s42/results/summary.json) | 84.4289 | 84.6644 | +0.2355 | 20.0417 | 19.7784 |
| [C](../experiments/da/aggregation/20261215_temporal_chain_c_ablation_s42/results/summary.json) | 84.4148 | 84.6065 | +0.1917 | 19.9524 | 19.6006 |
| [D / GGGG+GELU](../experiments/da/aggregation/20261215_temporal_chain_d_ablation_s42/results/summary.json) | 85.1314 | 85.4030 | +0.2716 | 20.3087 | 19.9238 |
| [HAP-RD / LLLG+Gate](../experiments/da/aggregation/20261215_temporal_chain_hap_rd_s42/results/summary.json) | 85.3461 | 85.5988 | +0.2527 | 19.4522 | 19.0608 |
| [F1](../experiments/da/aggregation/20261215_temporal_chain_f1_s42/results/summary.json) | 84.7227 | 84.9895 | +0.2668 | 19.4227 | 19.3246 |
| [F2](../experiments/da/aggregation/20261215_temporal_chain_f2_s42/results/summary.json) | 83.6433 | 83.9394 | +0.2961 | 20.0830 | 19.6758 |
| [HAP-RD-Lite 独立 Q](../experiments/da/aggregation/20261215_temporal_chain_hap_rd_lite_q4_s42/results/summary.json) | 83.6892 | 83.9811 | +0.2920 | 20.3351 | 20.1088 |
| [GGGG+Gate](../experiments/da/aggregation/20261215_temporal_chain_gl_gggg_gate_s42/results/summary.json) | 85.3199 | 85.5871 | +0.2672 | 19.5287 | 19.0944 |
| [GLLL+Gate](../experiments/da/aggregation/20261215_temporal_chain_gl_glll_gate_s42/results/summary.json) | 85.2147 | 85.4625 | +0.2478 | 19.6389 | 19.2068 |
| [LLLL+Gate](../experiments/da/aggregation/20261215_temporal_chain_gl_llll_gate_s42/results/summary.json) | 85.5609 | 85.8018 | +0.2409 | 20.0559 | 19.6583 |
| [GLLL+GELU](../experiments/da/aggregation/20261215_temporal_chain_gl_glll_gelumlp_s42/results/summary.json) | 85.5066 | 85.7537 | +0.2471 | 19.7108 | 19.3462 |
| [LLLG+GELU](../experiments/da/aggregation/20261215_temporal_chain_gl_lllg_gelumlp_s42/results/summary.json) | 85.5263 | 85.7832 | +0.2569 | 19.2180 | 18.7809 |
| [LLLL+GELU](../experiments/da/aggregation/20261215_temporal_chain_gl_llll_gelumlp_s42/results/summary.json) | 84.7780 | 85.0319 | +0.2539 | 20.4075 | 20.0587 |

## 哪些结论得到保留

- HAP-RD 相对 PT-RD 的 AUC 优势由 0.5545 变为 0.5620。C 到 D 的增益由 0.7165 变为 0.7965，D 到 HAP-RD 由 0.2147 变为 0.1958。B 到 C 在 seed 42 下原本就下降 0.0141，时序后下降 0.0579。F2 到独立 Q Lite 的增益从 0.0458 缩小到 0.0417。
- 主链七个相邻步骤中，逐场景 AUC 差值没有严格正负反转。宏平均 EER 的 28 对中 4 对互换次序，分别是 PT-RD 与 D、PT-RD 与 Lite、B 与 F2、HAP-RD 与 F1。
- LGGD 八种组合的宏平均 AUC 和 EER 排序均保持。Gate 下 LLLG 相对 GLLL 的 AUC 优势由 0.1314 增至 0.1363。固定 LLLG 时，GELU 的 AUC 和 EER 都更好。单种子 AUC 最高的是 LLLL+Gate，EER 最低的是 LLLG+GELU。不能据此宣称 LLLG+Gate 在所有组合中最优。
- 此前 [HAP-RD 的固定位置与标量对照](../experiments/da/audit/20261215_temporal_recheck_hap_rd_s42/README.md) 中，视觉匹配相对固定位置的 AUC 增益只有 0.0132。当前结论限于整个跨帧聚合步骤。训练阶段的梯度与对照见[实验设计](DA_TEMPORAL_GRADIENT.md)。

独立复核逐帧 CSV 的帧标识、标签、AUC/EER、宏平均和产物 SHA-256。推理使用 RTX 5880，峰值预留显存 4,606 MiB，未使用 A6000。

[第二阶段 HAP-RD 联合训练对照与系数分析](DA_TEMPORAL_JOINT_SEED42.md)
