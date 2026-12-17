# DA 三帧等权差异图评分 · seed 42

沿用[第一阶段](DA_TEMPORAL_SEED42.md)的 14 套单帧模型和测试视频。冻结权重，逐视频在教师第 12 层的 3×3 邻域内做最近邻匹配。前后帧差异图对齐到中心帧，三帧各占 1/3，缺失邻帧用中心帧填充。每层融合后才取 Top-5，保留各模型原有的层间聚合。分数归属于中心帧，需要一帧前瞻。

对照组为单帧和原配比（前 0.1、当前 0.8、后 0.1）。[评分实现](../scripts/da_temporal_eval.py)中的 λ 是邻帧总权重，等权时取 2/3。两种时序评分采用相同的[局部匹配与差异图计算](../model/temporal_patch.py)，单帧只使用中心帧差异。

七场景等权宏平均。相对单帧，14/14 的 AUC 上升，14/14 的 EER 下降。相对原配比，14/14 的 AUC 上升，14/14 的 EER 下降。单个模型的 AUC 和 EER 为百分数，差值为百分点，均按未舍入值计算。

14 种结构的宏平均变化再取均值，等权相对原配比的 AUC 提高 0.3079 个百分点，EER 降低 0.5000 个百分点。主链 PT-RD → B → C → D → HAP-RD → F1 → F2 → Lite 的七步 AUC 方向均保持。F2 → Lite 仅领先 0.0082 个百分点，EER 增加 0.4724 个百分点，适合描述为压缩参数后 AUC 接近。

## 七场景宏平均

| 结构 | 单帧 AUC ↑ | 原配比 AUC | 等权 AUC | 单帧 EER ↓ | 原配比 EER | 等权 EER |
|---|---:|---:|---:|---:|---:|---:|
| [PT-RD](../experiments/da/aggregation/20261217_temporal_equal_pt_rd_s42/results/summary.json) | 84.7916 | 85.0368 | 85.3185 | 20.2815 | 20.1749 | 19.5734 |
| [B](../experiments/da/aggregation/20261217_temporal_equal_b_ablation_s42/results/summary.json) | 84.4289 | 84.6644 | 84.9600 | 20.0417 | 19.7784 | 19.6147 |
| [C](../experiments/da/aggregation/20261217_temporal_equal_c_ablation_s42/results/summary.json) | 84.4148 | 84.6065 | 84.8329 | 19.9524 | 19.6006 | 19.2154 |
| [D / GGGG+GELU](../experiments/da/aggregation/20261217_temporal_equal_d_ablation_s42/results/summary.json) | 85.1314 | 85.4030 | 85.7381 | 20.3087 | 19.9238 | 19.4529 |
| [HAP-RD / LLLG+Gate](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/summary.json) | 85.3461 | 85.5988 | 85.8896 | 19.4522 | 19.0608 | 18.4975 |
| [F1](../experiments/da/aggregation/20261217_temporal_equal_f1_s42/results/summary.json) | 84.7227 | 84.9895 | 85.3306 | 19.4227 | 19.3246 | 18.8469 |
| [F2](../experiments/da/aggregation/20261217_temporal_equal_f2_s42/results/summary.json) | 83.6433 | 83.9394 | 84.2944 | 20.0830 | 19.6758 | 19.1595 |
| [Lite Q4](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_lite_q4_s42/results/summary.json) | 83.6892 | 83.9811 | 84.3026 | 20.3351 | 20.1088 | 19.6319 |
| [GGGG+Gate](../experiments/da/aggregation/20261217_temporal_equal_gl_gggg_gate_s42/results/summary.json) | 85.3199 | 85.5871 | 85.9145 | 19.5287 | 19.0944 | 18.4956 |
| [GLLL+Gate](../experiments/da/aggregation/20261217_temporal_equal_gl_glll_gate_s42/results/summary.json) | 85.2147 | 85.4625 | 85.7661 | 19.6389 | 19.2068 | 18.6677 |
| [GLLL+GELU](../experiments/da/aggregation/20261217_temporal_equal_gl_glll_gelumlp_s42/results/summary.json) | 85.5066 | 85.7537 | 86.0527 | 19.7108 | 19.3462 | 18.6982 |
| [LLLG+GELU](../experiments/da/aggregation/20261217_temporal_equal_gl_lllg_gelumlp_s42/results/summary.json) | 85.5263 | 85.7832 | 86.1081 | 19.2180 | 18.7809 | 18.1972 |
| [LLLL+Gate](../experiments/da/aggregation/20261217_temporal_equal_gl_llll_gate_s42/results/summary.json) | 85.5609 | 85.8018 | 86.0866 | 20.0559 | 19.6583 | 19.2670 |
| [LLLL+GELU](../experiments/da/aggregation/20261217_temporal_equal_gl_llll_gelumlp_s42/results/summary.json) | 84.7780 | 85.0319 | 85.3553 | 20.4075 | 20.0587 | 19.4742 |

## 消融方向

每行取后者减前者。D 复用 GGGG+GELU，HAP-RD 复用 LLLG+Gate。Lite 为四个独立 Q 的 rank-2 版本。

| 比较 | 单帧 ΔAUC | 原配比 ΔAUC | 等权 ΔAUC | 单帧 ΔEER | 原配比 ΔEER | 等权 ΔEER |
|---|---:|---:|---:|---:|---:|---:|
| PT-RD → HAP-RD / LLLG+Gate | +0.5545 | +0.5620 | +0.5711 | -0.8293 | -1.1140 | -1.0759 |
| PT-RD → B | -0.3627 | -0.3724 | -0.3585 | -0.2398 | -0.3965 | +0.0413 |
| B → C | -0.0141 | -0.0579 | -0.1271 | -0.0893 | -0.1778 | -0.3993 |
| C → D / GGGG+GELU | +0.7165 | +0.7965 | +0.9052 | +0.3563 | +0.3232 | +0.2374 |
| D / GGGG+GELU → HAP-RD / LLLG+Gate | +0.2147 | +0.1958 | +0.1515 | -0.8565 | -0.8630 | -0.9553 |
| HAP-RD / LLLG+Gate → F1 | -0.6234 | -0.6093 | -0.5589 | -0.0295 | +0.2638 | +0.3494 |
| F1 → F2 | -1.0793 | -1.0501 | -1.0362 | +0.6603 | +0.3511 | +0.3126 |
| F2 → Lite Q4 | +0.0458 | +0.0417 | +0.0082 | +0.2521 | +0.4331 | +0.4724 |
| D / GGGG+GELU → GGGG+Gate | +0.1885 | +0.1841 | +0.1764 | -0.7800 | -0.8294 | -0.9572 |
| GLLL+GELU → GLLL+Gate | -0.2919 | -0.2912 | -0.2866 | -0.0720 | -0.1395 | -0.0305 |
| LLLG+GELU → HAP-RD / LLLG+Gate | -0.1802 | -0.1844 | -0.2185 | +0.2342 | +0.2799 | +0.3003 |
| LLLL+GELU → LLLL+Gate | +0.7829 | +0.7699 | +0.7313 | -0.3516 | -0.4005 | -0.2072 |

相对单帧，全部结构的 91 对比较中，AUC 排序变化 4 对，EER 排序变化 15 对。

相对单帧，LGGD 的 28 对比较中，AUC 排序变化 2 对，EER 排序变化 1 对。

相对原配比，全部结构的 91 对比较中，AUC 排序变化 4 对，EER 排序变化 8 对。

相对原配比，LGGD 的 28 对比较中，AUC 排序变化 2 对，EER 排序变化 1 对。

两种对照下发生 AUC 反转的四对相同。等权后 F1 和 LLLL+GELU 都超过 PT-RD。LGGD 内，GGGG+Gate 超过 LLLG+Gate，LLLG+GELU 超过 LLLL+Gate。四种排列各自的 Gate 对 GELU 的 AUC 优劣方向保持，GGGG 和 LLLL 为正，GLLL 和 LLLG 为负。

## HAP-RD 各场景

| 场景 | 单帧 AUC | 原配比 AUC | 等权 AUC | 单帧 EER | 原配比 EER | 等权 EER |
|---|---:|---:|---:|---:|---:|---:|
| [railway](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/railway.json) | 95.5882 | 95.9676 | 96.4373 | 10.0737 | 9.9509 | 8.5995 |
| [solar](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/solar.json) | 89.6214 | 90.5142 | 91.6039 | 17.6719 | 16.6466 | 15.5006 |
| [vehicle](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/vehicle.json) | 61.4669 | 61.5255 | 61.5666 | 38.9759 | 38.5542 | 38.6747 |
| [highway](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/highway.json) | 94.4040 | 94.8369 | 95.3613 | 16.6595 | 15.7124 | 14.5502 |
| [bike](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/bike.json) | 97.6678 | 97.6785 | 97.6919 | 4.5746 | 4.5277 | 4.5121 |
| [farmland](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/farmland.json) | 99.4528 | 99.5237 | 99.5617 | 5.4183 | 5.4183 | 4.8981 |
| [crossroads](../experiments/da/aggregation/20261217_temporal_equal_hap_rd_s42/results/crossroads.json) | 59.2215 | 59.1452 | 59.0043 | 42.7913 | 42.6158 | 42.7474 |

相对原配比，HAP-RD 在六个场景提高了 AUC，十字路口下降 0.1409 个百分点。EER 在机动车环岛和十字路口上升。

### HAP-RD 在固定召回要求下的误报率

逐场景按分数从高到低扫过全部阈值，在召回率首次达到目标时读取正常帧误报率，再等权平均七个场景。下表为测试集 ROC 曲线的描述性比较，未设定部署阈值。

| 召回率要求 | 单帧 FPR ↓ | 原配比 FPR ↓ | 等权 FPR ↓ |
|---|---:|---:|---:|
| ≥90% | 31.8643% | 30.8891% | 29.4512% |
| ≥95% | 39.0600% | 38.1433% | 35.9955% |

## 复核范围

运行源码为 `18a5b673431de21b7cd2d5f765fb92a205d0531b`。逐场景核对 98 个模型的权重 SHA-256 与第一阶段记录、测试划分指纹、视频、帧号和标签。每种结构的 22 段视频共 35,843 帧。与第一阶段单帧 CSV 的最大分数绝对差为 0。用逐帧 CSV 重算场景 AUC 与 FPR[argmin |1−TPR−FPR|] 并核对宏平均，检查 14 份产物清单中的大小与 SHA-256。

仅在 DA 的 seed 42 上作配对比较。测试集上的比较属于探索性分析，不能据此认定等权为最优权重。三帧对称融合对时间反转不敏感，也可能压低只持续一帧的真实异常。
