# 实验导航

共 278 个活动实验；另有 22 个已归档的中断/失败尝试，归档目录和完整记录仍保留。状态来自各目录的 `record.json`；`unknown` 表示缺证据，不表示失败。

| 数据集 | 方向 | 数量 | 入口 |
|---|---|---:|---|
| `da` | `aggregation` | 80 | [查看](#da-aggregation) |
| `da` | `appearance` | 104 | [查看](#da-appearance) |
| `da` | `audit` | 10 | [查看](#da-audit) |
| `da` | `behavior` | 2 | [查看](#da-behavior) |
| `da` | `boundary` | 30 | [查看](#da-boundary) |
| `da` | `fusion` | 2 | [查看](#da-fusion) |
| `da` | `gating` | 2 | [查看](#da-gating) |
| `uit` | `appearance` | 28 | [查看](#uit-appearance) |
| `Ins` | `appearance` | 18 | [查看](#ins--appearance) |
| `Ins` | `aggregation` | 2 | [查看](#ins--aggregation) |

## da / aggregation

[三帧等权与原配比对照 · seed 42](../docs/DA_TEMPORAL_EQUAL_SEED42.md) · [阶段二 seed 43 双卡队列](../docs/DA_TEMPORAL_SEED43.md) · [Grouped 全链验证](../docs/DA_GROUPED_CHAIN_SEED42.md) · [DA seed 42 免训练时序消融](../docs/DA_TEMPORAL_SEED42.md) · [HAP-RD 四组联合训练复盘](../docs/DA_TEMPORAL_JOINT_SEED42.md) · [梯度推导](../docs/DA_TEMPORAL_GRADIENT.md)

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261217_temporal_equal_b_ablation_s42](da/aggregation/20261217_temporal_equal_b_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_b_ablation_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_c_ablation_s42](da/aggregation/20261217_temporal_equal_c_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_c_ablation_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_d_ablation_s42](da/aggregation/20261217_temporal_equal_d_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_d_ablation_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_f1_s42](da/aggregation/20261217_temporal_equal_f1_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_f1_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_f2_s42](da/aggregation/20261217_temporal_equal_f2_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_f2_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_gggg_gate_s42](da/aggregation/20261217_temporal_equal_gl_gggg_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_gggg_gate_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_glll_gate_s42](da/aggregation/20261217_temporal_equal_gl_glll_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_glll_gate_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_glll_gelumlp_s42](da/aggregation/20261217_temporal_equal_gl_glll_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_glll_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_lllg_gelumlp_s42](da/aggregation/20261217_temporal_equal_gl_lllg_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_lllg_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_llll_gate_s42](da/aggregation/20261217_temporal_equal_gl_llll_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_llll_gate_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_gl_llll_gelumlp_s42](da/aggregation/20261217_temporal_equal_gl_llll_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_gl_llll_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_hap_rd_lite_q4_s42](da/aggregation/20261217_temporal_equal_hap_rd_lite_q4_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_hap_rd_lite_q4_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_hap_rd_s42](da/aggregation/20261217_temporal_equal_hap_rd_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_hap_rd_s42/results/summary.json) | 1 | 0 |
| [20261217_temporal_equal_pt_rd_s42](da/aggregation/20261217_temporal_equal_pt_rd_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261217_temporal_equal_pt_rd_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_pt_rd_s42](da/aggregation/20261215_temporal_chain_pt_rd_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_pt_rd_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_b_ablation_s42](da/aggregation/20261215_temporal_chain_b_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_b_ablation_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_c_ablation_s42](da/aggregation/20261215_temporal_chain_c_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_c_ablation_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_d_ablation_s42](da/aggregation/20261215_temporal_chain_d_ablation_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_d_ablation_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_hap_rd_s42](da/aggregation/20261215_temporal_chain_hap_rd_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_hap_rd_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_f1_s42](da/aggregation/20261215_temporal_chain_f1_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_f1_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_f2_s42](da/aggregation/20261215_temporal_chain_f2_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_f2_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_hap_rd_lite_q4_s42](da/aggregation/20261215_temporal_chain_hap_rd_lite_q4_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_hap_rd_lite_q4_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_gggg_gate_s42](da/aggregation/20261215_temporal_chain_gl_gggg_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_gggg_gate_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_glll_gate_s42](da/aggregation/20261215_temporal_chain_gl_glll_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_glll_gate_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_glll_gelumlp_s42](da/aggregation/20261215_temporal_chain_gl_glll_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_glll_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_lllg_gelumlp_s42](da/aggregation/20261215_temporal_chain_gl_lllg_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_lllg_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_llll_gate_s42](da/aggregation/20261215_temporal_chain_gl_llll_gate_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_llll_gate_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_chain_gl_llll_gelumlp_s42](da/aggregation/20261215_temporal_chain_gl_llll_gelumlp_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_chain_gl_llll_gelumlp_s42/results/summary.json) | 1 | 0 |
| [20261215_temporal_joint_single_s42](da/aggregation/20261215_temporal_joint_single_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_joint_single_s42/results/summary.json) | 1 | 7 |
| [20261215_temporal_joint_fixed_s42](da/aggregation/20261215_temporal_joint_fixed_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_joint_fixed_s42/results/summary.json) | 1 | 7 |
| [20261215_temporal_joint_shared_s42](da/aggregation/20261215_temporal_joint_shared_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_joint_shared_s42/results/summary.json) | 1 | 7 |
| [20261216_temporal_joint_hap_rd_s43](da/aggregation/20261216_temporal_joint_hap_rd_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_hap_rd_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_lllg_gelumlp_s43](da/aggregation/20261216_temporal_joint_gl_lllg_gelumlp_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_lllg_gelumlp_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_single_s43](da/aggregation/20261216_temporal_joint_single_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_single_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_fixed_s43](da/aggregation/20261216_temporal_joint_fixed_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_fixed_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_shared_s43](da/aggregation/20261216_temporal_joint_shared_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_shared_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_pt_rd_s43](da/aggregation/20261216_temporal_joint_pt_rd_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_pt_rd_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_b_ablation_s43](da/aggregation/20261216_temporal_joint_b_ablation_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_b_ablation_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_c_ablation_s43](da/aggregation/20261216_temporal_joint_c_ablation_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_c_ablation_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_d_ablation_s43](da/aggregation/20261216_temporal_joint_d_ablation_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_d_ablation_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_gggg_gate_s43](da/aggregation/20261216_temporal_joint_gl_gggg_gate_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_gggg_gate_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_glll_gate_s43](da/aggregation/20261216_temporal_joint_gl_glll_gate_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_glll_gate_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_glll_gelumlp_s43](da/aggregation/20261216_temporal_joint_gl_glll_gelumlp_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_glll_gelumlp_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_llll_gate_s43](da/aggregation/20261216_temporal_joint_gl_llll_gate_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_llll_gate_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_gl_llll_gelumlp_s43](da/aggregation/20261216_temporal_joint_gl_llll_gelumlp_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_gl_llll_gelumlp_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_f1_s43](da/aggregation/20261216_temporal_joint_f1_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_f1_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_f2_s43](da/aggregation/20261216_temporal_joint_f2_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_f2_s43/record.json) | 1 | 0 |
| [20261216_temporal_joint_hap_rd_lite_q4_s43](da/aggregation/20261216_temporal_joint_hap_rd_lite_q4_s43/README.md) | `running` | [调度记录](da/aggregation/20261216_temporal_joint_hap_rd_lite_q4_s43/record.json) | 1 | 0 |
| [20261215_grouped_chain_b_ablation_s42](da/aggregation/20261215_grouped_chain_b_ablation_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_b_ablation_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_b_ablation_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_c_ablation_s42](da/aggregation/20261215_grouped_chain_c_ablation_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_c_ablation_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_c_ablation_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_d_ablation_s42](da/aggregation/20261215_grouped_chain_d_ablation_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_d_ablation_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_d_ablation_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_f1_s42](da/aggregation/20261215_grouped_chain_f1_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_grouped_chain_f1_s42/results/summary.json) | 1 | 7 |
| [20261215_grouped_chain_f2_s42](da/aggregation/20261215_grouped_chain_f2_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_grouped_chain_f2_s42/results/summary.json) | 1 | 7 |
| [20261215_grouped_chain_gl_gggg_gate_s42](da/aggregation/20261215_grouped_chain_gl_gggg_gate_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_gggg_gate_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_gggg_gate_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_gl_glll_gate_s42](da/aggregation/20261215_grouped_chain_gl_glll_gate_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_glll_gate_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_glll_gate_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_gl_glll_gelumlp_s42](da/aggregation/20261215_grouped_chain_gl_glll_gelumlp_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_glll_gelumlp_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_glll_gelumlp_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_gl_lllg_gelumlp_s42](da/aggregation/20261215_grouped_chain_gl_lllg_gelumlp_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_lllg_gelumlp_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_lllg_gelumlp_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_gl_llll_gate_s42](da/aggregation/20261215_grouped_chain_gl_llll_gate_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_llll_gate_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_llll_gate_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_gl_llll_gelumlp_s42](da/aggregation/20261215_grouped_chain_gl_llll_gelumlp_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_gl_llll_gelumlp_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_gl_llll_gelumlp_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_chain_hap_rd_lite_q4_s42](da/aggregation/20261215_grouped_chain_hap_rd_lite_q4_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_grouped_chain_hap_rd_lite_q4_s42/results/summary.json) | 1 | 7 |
| [20261215_grouped_chain_pt_rd_s42](da/aggregation/20261215_grouped_chain_pt_rd_s42/README.md) | `cancelled` | [五场景完成](da/aggregation/20261215_grouped_chain_pt_rd_s42/record.json) · [续跑两场景](da/aggregation/20261215_grouped_split_pt_rd_s42/results/summary.json) | 1 | 5 |
| [20261215_grouped_split_pt_rd_s42](da/aggregation/20261215_grouped_split_pt_rd_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_pt_rd_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_b_ablation_s42](da/aggregation/20261215_grouped_split_b_ablation_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_b_ablation_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_c_ablation_s42](da/aggregation/20261215_grouped_split_c_ablation_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_c_ablation_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_d_ablation_s42](da/aggregation/20261215_grouped_split_d_ablation_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_d_ablation_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_gggg_gate_s42](da/aggregation/20261215_grouped_split_gl_gggg_gate_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_gggg_gate_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_glll_gelumlp_s42](da/aggregation/20261215_grouped_split_gl_glll_gelumlp_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_glll_gelumlp_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_glll_gate_s42](da/aggregation/20261215_grouped_split_gl_glll_gate_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_glll_gate_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_lllg_gelumlp_s42](da/aggregation/20261215_grouped_split_gl_lllg_gelumlp_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_lllg_gelumlp_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_llll_gelumlp_s42](da/aggregation/20261215_grouped_split_gl_llll_gelumlp_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_llll_gelumlp_s42/results/summary.json) | 1 | 2 |
| [20261215_grouped_split_gl_llll_gate_s42](da/aggregation/20261215_grouped_split_gl_llll_gate_s42/README.md) | `completed` | [两场景结果](da/aggregation/20261215_grouped_split_gl_llll_gate_s42/results/summary.json) | 1 | 2 |
| [20261215_temporal_joint_grouped_s42](da/aggregation/20261215_temporal_joint_grouped_s42/README.md) | `completed` | [results/summary.json](da/aggregation/20261215_temporal_joint_grouped_s42/results/summary.json) | 1 | 7 |
| [20261215_temporal_patch_hap_rd_s42](da/aggregation/20261215_temporal_patch_hap_rd_s42/README.md) | `failed` | failed | 1 | 0 |
| [20260928_agg_explore](da/aggregation/20260928_agg_explore/RECORD.md) | `unknown` | [loss_compare.csv](da/aggregation/20260928_agg_explore/loss_compare.csv) | 10 | 0 |
| [20261009_student_adapter_channel_s42](da/aggregation/20261009_student_adapter_channel_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261009_student_adapter_none_s42](da/aggregation/20261009_student_adapter_none_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261009_student_adapter_spatial_s42](da/aggregation/20261009_student_adapter_spatial_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261119_laga_lggd_a0_s42](da/aggregation/20261119_laga_lggd_a0_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261119_laga_lggd_a0_s43](da/aggregation/20261119_laga_lggd_a0_s43/README.md) | `completed` | 未找到 | 1 |  |
| [20261119_laga_lggd_a0_s44](da/aggregation/20261119_laga_lggd_a0_s44/README.md) | `completed` | 未找到 | 1 |  |

## da / appearance

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261212_scene_budget10k_dinomaly2_b_s1](da/appearance/20261212_scene_budget10k_dinomaly2_b_s1/README.md) | `completed` | [results/summary.json](da/appearance/20261212_scene_budget10k_dinomaly2_b_s1/results/summary.json) | 1 | 7 |
| [20261211_scene_dinomaly2_b_s1](da/appearance/20261211_scene_dinomaly2_b_s1/README.md) | `running` | [已恢复](da/appearance/20261211_scene_dinomaly2_b_s1/results/budget_resume.json) | 1 | 1 |
| [20261211_pooled_dinomaly2_hap_rd_s42](da/appearance/20261211_pooled_dinomaly2_hap_rd_s42/README.md) | `completed` | [results/summary.json](da/appearance/20261211_pooled_dinomaly2_hap_rd_s42/results/summary.json) | 1 | 4 |
| [20260611_rd_baseline](da/appearance/20260611_rd_baseline/RECORD.md) | `completed` | [results_mean.csv](da/appearance/20260611_rd_baseline/results_mean.csv)、[results.csv](da/appearance/20260611_rd_baseline/results.csv)、[report.md](da/appearance/20260611_rd_baseline/report.md) | 2 | 7 |
| [20260612_rd_alltap](da/appearance/20260612_rd_alltap/RECORD.md) | `completed` | [results.csv](da/appearance/20260612_rd_alltap/results.csv) | 1 | 7 |
| [20260612_rd_noln](da/appearance/20260612_rd_noln/RECORD.md) | `completed` | [results.csv](da/appearance/20260612_rd_noln/results.csv) | 1 | 7 |
| [20260612_rd_notopk](da/appearance/20260612_rd_notopk/RECORD.md) | `completed` | [results.csv](da/appearance/20260612_rd_notopk/results.csv) | 1 | 7 |
| [20260613_deit_teacher](da/appearance/20260613_deit_teacher/RECORD.md) | `completed` | [results.csv](da/appearance/20260613_deit_teacher/results.csv) | 2 | 7 |
| [20260706_signal_analysis](da/appearance/20260706_signal_analysis/RECORD.md) | `unknown` | 未找到 | 0 | 180 |
| [20260708_deep_seed42](da/appearance/20260708_deep_seed42/RECORD.md) | `unknown` | 未找到 | 0 | 7 |
| [20260708_probe_binary](da/appearance/20260708_probe_binary/RECORD.md) | `unknown` | 未找到 | 0 | 28 |
| [20260709_middeep_seed42](da/appearance/20260709_middeep_seed42/RECORD.md) | `unknown` | 未找到 | 0 | 7 |
| [20260710_deep_seed43](da/appearance/20260710_deep_seed43/RECORD.md) | `unknown` | 未找到 | 0 | 1 |
| [20260710_middeep_seed43](da/appearance/20260710_middeep_seed43/RECORD.md) | `unknown` | 未找到 | 0 | 1 |
| [20260710_v2_seed43](da/appearance/20260710_v2_seed43/RECORD.md) | `unknown` | 未找到 | 0 | 21 |
| [20260710_v2_seed44](da/appearance/20260710_v2_seed44/RECORD.md) | `unknown` | 未找到 | 0 | 21 |
| [20261012_structural_mixer_glll_s42](da/appearance/20261012_structural_mixer_glll_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261012_student_internal_screen_s42](da/appearance/20261012_student_internal_screen_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261012_student_width192_glll_s42](da/appearance/20261012_student_width192_glll_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261013_ocbe_depthrank2_hidden128_s42](da/appearance/20261013_ocbe_depthrank2_hidden128_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_ocbe_depthrank2_learnableorth_h128_s42](da/appearance/20261013_ocbe_depthrank2_learnableorth_h128_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_ocbe_depthrank2_randomorth_h128_s42](da/appearance/20261013_ocbe_depthrank2_randomorth_h128_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_ocbe_hidden128_dense_s42](da/appearance/20261013_ocbe_hidden128_dense_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261013_seed43_glll192_ocbe128_rank2_s43](da/appearance/20261013_seed43_glll192_ocbe128_rank2_s43/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_seed43_glll192_ocbe128_s43](da/appearance/20261013_seed43_glll192_ocbe128_s43/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_seed43_glll192_ocbe512_s43](da/appearance/20261013_seed43_glll192_ocbe512_s43/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_seed43_glll768_ocbe512_s43](da/appearance/20261013_seed43_glll768_ocbe512_s43/README.md) | `completed` | 未找到 | 4 |  |
| [20261013_student_width384_glll_s42](da/appearance/20261013_student_width384_glll_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261014_depthretain_fixedinit_h128_s42](da/appearance/20261014_depthretain_fixedinit_h128_s42/README.md) | `completed` | 未找到 | 5 |  |
| [20261014_depthretain_randominit_h128_s42](da/appearance/20261014_depthretain_randominit_h128_s42/README.md) | `completed` | 未找到 | 5 |  |
| [20261015_depthretain_group4_fixedinit_dtypefix_h128_s42](da/appearance/20261015_depthretain_group4_fixedinit_dtypefix_h128_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261015_depthretain_group4_fixedinit_h128_s42](da/appearance/20261015_depthretain_group4_fixedinit_h128_s42/README.md) | `failed` | 未找到 | 5 |  |
| [20261015_depthretain_group4_randominit_dtypefix_h128_s42](da/appearance/20261015_depthretain_group4_randominit_dtypefix_h128_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261015_depthretain_group4_randominit_h128_s42](da/appearance/20261015_depthretain_group4_randominit_h128_s42/README.md) | `failed` | 未找到 | 5 |  |
| [20261022_ocbe_dgt64_s42](da/appearance/20261022_ocbe_dgt64_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261023_ocbe_dgt_bilinear_ckpt_s42](da/appearance/20261023_ocbe_dgt_bilinear_ckpt_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261023_ocbe_dgt_bilinear_s42](da/appearance/20261023_ocbe_dgt_bilinear_s42/README.md) | `cancelled` | 未找到 | 4 |  |
| [20261023_ocbe_dgt_crossattn_pool_ckpt_s42](da/appearance/20261023_ocbe_dgt_crossattn_pool_ckpt_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261023_ocbe_dgt_crossattn_pool_s42](da/appearance/20261023_ocbe_dgt_crossattn_pool_s42/README.md) | `cancelled` | 未找到 | 4 |  |
| [20261023_ocbe_dgt_nograph_ckpt_s42](da/appearance/20261023_ocbe_dgt_nograph_ckpt_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261023_ocbe_dgt_nograph_s42](da/appearance/20261023_ocbe_dgt_nograph_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261024_ocbe_resdepth_gb_s42](da/appearance/20261024_ocbe_resdepth_gb_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261024_ocbe_resdepth_scorealigned_s42](da/appearance/20261024_ocbe_resdepth_scorealigned_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261024_ocbe_slots16_s42](da/appearance/20261024_ocbe_slots16_s42/README.md) | `completed` | 未找到 | 6 |  |
| [20261027_ocbe_crossdepth_mixer_s42](da/appearance/20261027_ocbe_crossdepth_mixer_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261027_ocbe_lcdb_vectorized_s42](da/appearance/20261027_ocbe_lcdb_vectorized_s42/README.md) | `completed` | 未找到 | 5 |  |
| [20261027_ocbe_sgf_base_r48_s42](da/appearance/20261027_ocbe_sgf_base_r48_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261027_ocbe_sgf_mix_r48_s42](da/appearance/20261027_ocbe_sgf_mix_r48_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261028_ocbe_gram_side_s42](da/appearance/20261028_ocbe_gram_side_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261028_ocbe_residual_energy_s42](da/appearance/20261028_ocbe_residual_energy_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261028_ocbe_svd_rank64_s42](da/appearance/20261028_ocbe_svd_rank64_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261028_rank2_checkpoint_refresh_s42](da/appearance/20261028_rank2_checkpoint_refresh_s42/README.md) | `completed` | 未找到 | 3 |  |
| [20261029_ocbe_group_context_w64_s42](da/appearance/20261029_ocbe_group_context_w64_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261029_ocbe_svd_e2e_rank64_rerun1_s42](da/appearance/20261029_ocbe_svd_e2e_rank64_rerun1_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261029_ocbe_svd_e2e_rank64_s42](da/appearance/20261029_ocbe_svd_e2e_rank64_s42/README.md) | `cancelled` | 未找到 | 2 |  |
| [20261029_ocbe_svd_rank64_s43](da/appearance/20261029_ocbe_svd_rank64_s43/README.md) | `completed` | 未找到 | 3 |  |
| [20261029_rank2_baseline30_rerun1_s42](da/appearance/20261029_rank2_baseline30_rerun1_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261029_rank2_baseline30_s42](da/appearance/20261029_rank2_baseline30_s42/README.md) | `cancelled` | 未找到 | 2 |  |
| [20261029_rank2_checkpoint_refresh_s43](da/appearance/20261029_rank2_checkpoint_refresh_s43/README.md) | `completed` | 未找到 | 3 |  |
| [20261030_ocbe_group_block_lr_r128_s42](da/appearance/20261030_ocbe_group_block_lr_r128_s42/README.md) | `completed` | 未找到 | 4 |  |
| [20261102_student12_gl768_retry1_s42](da/appearance/20261102_student12_gl768_retry1_s42/README.md) | `running` | 未找到 | 1 |  |
| [20261102_student12_gl768_retry2_s42](da/appearance/20261102_student12_gl768_retry2_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261102_student12_gl768_retry3_s42](da/appearance/20261102_student12_gl768_retry3_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261102_student12_gl768_retry4_s42](da/appearance/20261102_student12_gl768_retry4_s42/README.md) | `failed` | 未找到 | 1 |  |
| [20261102_student12_gl768_retry5_s42](da/appearance/20261102_student12_gl768_retry5_s42/README.md) | `running` | 未找到 | 1 |  |
| [20261102_student12_gl768_s42](da/appearance/20261102_student12_gl768_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261102_student12_plain_retry1_s42](da/appearance/20261102_student12_plain_retry1_s42/README.md) | `running` | 未找到 | 1 |  |
| [20261102_student12_plain_retry2_s42](da/appearance/20261102_student12_plain_retry2_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261102_student12_plain_retry3_s42](da/appearance/20261102_student12_plain_retry3_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261102_student12_plain_retry4_s42](da/appearance/20261102_student12_plain_retry4_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261102_student12_plain_s42](da/appearance/20261102_student12_plain_s42/README.md) | `cancelled` | 未找到 | 1 |  |
| [20261103_student12_gl768_retry_failed3_s42](da/appearance/20261103_student12_gl768_retry_failed3_s42/README.md) | `completed` | 未找到 | 2 |  |
| [20261103_student12_plain12_failed3_retry_s42](da/appearance/20261103_student12_plain12_failed3_retry_s42/README.md) | `cancelled` | 未找到 | 2 |  |
| [20261103_variant_matrix_v0_rd_s12_t4_h512_s42](da/appearance/20261103_variant_matrix_v0_rd_s12_t4_h512_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261103_variant_matrix_v1_rd_s4_t12_h512_s42](da/appearance/20261103_variant_matrix_v1_rd_s4_t12_h512_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261103_variant_matrix_v2_rd_s4_t12_gl768_h512_s42](da/appearance/20261103_variant_matrix_v2_rd_s4_t12_gl768_h512_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261103_variant_matrix_v3_rd_s4_t12_gl192_h512_s42](da/appearance/20261103_variant_matrix_v3_rd_s4_t12_gl192_h512_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261103_variant_matrix_v4_rd_s4_t12_gl192_h128_s42](da/appearance/20261103_variant_matrix_v4_rd_s4_t12_gl192_h128_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261103_variant_matrix_v5_rd_s4_t12_gl192_h128_qr2_s42](da/appearance/20261103_variant_matrix_v5_rd_s4_t12_gl192_h128_qr2_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261126_podp_q_per_group_s42](da/appearance/20261126_podp_q_per_group_s42/README.md) | `completed` | [results/summary.md](da/appearance/20261126_podp_q_per_group_s42/results/summary.md) | 1 |  |
| [20261126_podp_q_per_group_s43](da/appearance/20261126_podp_q_per_group_s43/README.md) | `completed` | [results/summary.md](da/appearance/20261126_podp_q_per_group_s43/results/summary.md) | 1 |  |
| [20261126_podp_q_per_group_s44](da/appearance/20261126_podp_q_per_group_s44/README.md) | `completed` | [results/summary.md](da/appearance/20261126_podp_q_per_group_s44/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_lite_q4_s42](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s42/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s42/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_lite_q4_s43](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s43/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s43/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_lite_q4_s44](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s44/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_lite_q4_s44/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_s42](da/appearance/20261203_heatmaps_hap_rd_s42/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_s42/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_s43](da/appearance/20261203_heatmaps_hap_rd_s43/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_s43/results/summary.md) | 1 |  |
| [20261203_heatmaps_hap_rd_s44](da/appearance/20261203_heatmaps_hap_rd_s44/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_hap_rd_s44/results/summary.md) | 1 |  |
| [20261203_heatmaps_pt_rd_s42](da/appearance/20261203_heatmaps_pt_rd_s42/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_pt_rd_s42/results/summary.md) | 1 |  |
| [20261203_heatmaps_pt_rd_s43](da/appearance/20261203_heatmaps_pt_rd_s43/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_pt_rd_s43/results/summary.md) | 1 |  |
| [20261203_heatmaps_pt_rd_s44](da/appearance/20261203_heatmaps_pt_rd_s44/README.md) | `completed` | [results/summary.md](da/appearance/20261203_heatmaps_pt_rd_s44/results/summary.md) | 1 |  |
| [20261203_pt_rd_flatten_s42](da/appearance/20261203_pt_rd_flatten_s42/README.md) | `completed` | [results/summary.md](da/appearance/20261203_pt_rd_flatten_s42/results/summary.md) | 2 |  |
| [20261203_pt_rd_flatten_s43](da/appearance/20261203_pt_rd_flatten_s43/README.md) | `completed` | [results/summary.md](da/appearance/20261203_pt_rd_flatten_s43/results/summary.md) | 1 |  |
| [20261203_pt_rd_flatten_s44](da/appearance/20261203_pt_rd_flatten_s44/README.md) | `completed` | [results/summary.md](da/appearance/20261203_pt_rd_flatten_s44/results/summary.md) | 1 |  |
| [ablations](da/appearance/ablations/RECORD.md) | `unknown` | 未找到 | 1 | 0 |
| [202606_code_dim16_all_scenes](da/appearance/codedim/202606_code_dim16_all_scenes/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/202606_code_dim16_all_scenes/results.csv) | 1 | 7 |
| [cd128](da/appearance/codedim/cd128/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/cd128/results.csv) | 1 | 1 |
| [cd16](da/appearance/codedim/cd16/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/cd16/results.csv) | 1 | 1 |
| [cd256](da/appearance/codedim/cd256/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/cd256/results.csv) | 1 | 1 |
| [cd32](da/appearance/codedim/cd32/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/cd32/results.csv) | 1 | 1 |
| [cd8](da/appearance/codedim/cd8/RECORD.md) | `completed` | [results.csv](da/appearance/codedim/cd8/results.csv) | 1 | 1 |
| [20260624_uniform_ref](da/appearance/laa/20260624_uniform_ref/RECORD.md) | `unknown` | 未找到 | 1 | 7 |
| [20260625_laa_variantA](da/appearance/laa/20260625_laa_variantA/RECORD.md) | `unknown` | 未找到 | 1 | 7 |
| [20260625_laa_zscore](da/appearance/laa/20260625_laa_zscore/RECORD.md) | `unknown` | 未找到 | 1 | 7 |

## da / audit

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261215_temporal_recheck_hap_rd_s42](da/audit/20261215_temporal_recheck_hap_rd_s42/README.md) | `completed` | [results/summary.json](da/audit/20261215_temporal_recheck_hap_rd_s42/results/summary.json) | 1 | 0 |
| [20260619_leakage_audit](da/audit/20260619_leakage_audit/RECORD.md) | `unknown` | 未找到 | 4 | 0 |
| [20261026_lightweight_profile_fp32_s42](da/audit/20261026_lightweight_profile_fp32_s42/README.md) | `completed` | 未找到 | 2 |  |
| [20261026_rank2_cacheq_fp32_s42](da/audit/20261026_rank2_cacheq_fp32_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261026_rank2_cacheq_timingonly_s42](da/audit/20261026_rank2_cacheq_timingonly_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261026_rank2_projection_fused_s42](da/audit/20261026_rank2_projection_fused_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261026_rank2_projection_launch_s42](da/audit/20261026_rank2_projection_launch_s42/README.md) | `failed` | 未找到 | 1 |  |
| [20261026_rank2_projection_launchfix_s42](da/audit/20261026_rank2_projection_launchfix_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261026_rank2_projection_singlecuda_s42](da/audit/20261026_rank2_projection_singlecuda_s42/README.md) | `completed` | 未找到 | 1 |  |
| [20261027_dgt_qfusion_rebenchmark_s42](da/audit/20261027_dgt_qfusion_rebenchmark_s42/README.md) | `completed` | 未找到 | 2 |  |

## da / behavior

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20260612_motion_probe1](da/behavior/20260612_motion_probe1/RECORD.md) | `completed` | [results.csv](da/behavior/20260612_motion_probe1/results.csv) | 1 | 0 |
| [detection_preview_legacy](da/behavior/detection_preview_legacy/RECORD.md) | `unknown` | 未找到 | 1 | 0 |

## da / boundary

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [_architecture_study](da/boundary/dlbm/diagnostics/_architecture_study/RECORD.md) | `unknown` | 未找到 | 0 | 13 |
| [_small_v007](da/boundary/dlbm/diagnostics/_small_v007/RECORD.md) | `unknown` | 未找到 | 0 | 3 |
| [_small_v007_rank](da/boundary/dlbm/diagnostics/_small_v007_rank/RECORD.md) | `unknown` | 未找到 | 0 | 3 |
| [_small_v008](da/boundary/dlbm/diagnostics/_small_v008/RECORD.md) | `unknown` | 未找到 | 0 | 3 |
| [_small_v009_calibrated](da/boundary/dlbm/diagnostics/_small_v009_calibrated/RECORD.md) | `unknown` | 未找到 | 0 | 1 |
| [_small_v009_episode](da/boundary/dlbm/diagnostics/_small_v009_episode/RECORD.md) | `unknown` | 未找到 | 0 | 1 |
| [_small_v010_matcher](da/boundary/dlbm/diagnostics/_small_v010_matcher/RECORD.md) | `unknown` | 未找到 | 0 | 3 |
| [_small_v011_pseudo_consistency](da/boundary/dlbm/diagnostics/_small_v011_pseudo_consistency/RECORD.md) | `unknown` | 未找到 | 0 | 3 |
| [_smoke_v007](da/boundary/dlbm/diagnostics/_smoke_v007/RECORD.md) | `unknown` | 未找到 | 0 | 4 |
| [probe](da/boundary/dlbm/probe/RECORD.md) | `completed` | 未找到 | 0 | 7 |
| [dlbm_v001_topk_counterfactual](da/boundary/dlbm/runs/dlbm_v001_topk_counterfactual/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v001_topk_counterfactual/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v001_topk_counterfactual/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v001_topk_counterfactual/REVIEW.md) | 1 | 7 |
| [dlbm_v002_exact_suffix_gain](da/boundary/dlbm/runs/dlbm_v002_exact_suffix_gain/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v002_exact_suffix_gain/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v002_exact_suffix_gain/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v002_exact_suffix_gain/REVIEW.md) | 1 | 42 |
| [dlbm_v003_micro_adapt_target_probe](da/boundary/dlbm/runs/dlbm_v003_micro_adapt_target_probe/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v003_micro_adapt_target_probe/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v003_micro_adapt_target_probe/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v003_micro_adapt_target_probe/REVIEW.md) | 1 | 0 |
| [dlbm_v004_mask_localization_target_probe](da/boundary/dlbm/runs/dlbm_v004_mask_localization_target_probe/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v004_mask_localization_target_probe/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v004_mask_localization_target_probe/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v004_mask_localization_target_probe/REVIEW.md) | 1 | 7 |
| [dlbm_v005_gdas_bilevel_rank](da/boundary/dlbm/runs/dlbm_v005_gdas_bilevel_rank/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v005_gdas_bilevel_rank/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v005_gdas_bilevel_rank/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v005_gdas_bilevel_rank/REVIEW.md) | 2 | 35 |
| [dlbm_v006_paired_rollout_relation](da/boundary/dlbm/runs/dlbm_v006_paired_rollout_relation/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v006_paired_rollout_relation/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v006_paired_rollout_relation/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v006_paired_rollout_relation/REVIEW.md) | 1 | 42 |
| [dlbm_v008_neural_opening_order](da/boundary/dlbm/runs/dlbm_v008_neural_opening_order/RECORD.md) | `completed` | [summary.json](da/boundary/dlbm/runs/dlbm_v008_neural_opening_order/summary.json)、[summary.csv](da/boundary/dlbm/runs/dlbm_v008_neural_opening_order/summary.csv)、[REVIEW.md](da/boundary/dlbm/runs/dlbm_v008_neural_opening_order/REVIEW.md) | 1 | 35 |
| [dlbm_v012_order_transport](da/boundary/dlbm/runs/dlbm_v012_order_transport/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v013_predictive_order_gain](da/boundary/dlbm/runs/dlbm_v013_predictive_order_gain/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v014_predictive_order_novelty](da/boundary/dlbm/runs/dlbm_v014_predictive_order_novelty/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v015_fullscene_order_novelty](da/boundary/dlbm/runs/dlbm_v015_fullscene_order_novelty/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v016_crossfit_order_novelty](da/boundary/dlbm/runs/dlbm_v016_crossfit_order_novelty/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v017_dual_axis](da/boundary/dlbm/runs/dlbm_v017_dual_axis/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v018_dual_order_axis](da/boundary/dlbm/runs/dlbm_v018_dual_order_axis/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v019_critic_dual_axis](da/boundary/dlbm/runs/dlbm_v019_critic_dual_axis/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v020_joint_episode](da/boundary/dlbm/runs/dlbm_v020_joint_episode/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v021_raw_transport_dual_axis](da/boundary/dlbm/runs/dlbm_v021_raw_transport_dual_axis/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [dlbm_v022_raw_transport_video_consistent](da/boundary/dlbm/runs/dlbm_v022_raw_transport_video_consistent/RECORD.md) | `completed` | 未找到 | 1 | 3 |
| [probe](da/boundary/mask_dlbm/probe/RECORD.md) | `unknown` | 未找到 | 0 | 7 |
| [v001_relation_changepoint](da/boundary/mask_dlbm/runs/v001_relation_changepoint/RECORD.md) | `unknown` | 未找到 | 1 | 7 |

## da / fusion

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20260617_all_model](da/fusion/20260617_all_model/RECORD.md) | `completed` | [results_fusion.csv](da/fusion/20260617_all_model/results_fusion.csv) | 1 | 7 |
| [legacy_score_dump](da/fusion/legacy_score_dump/RECORD.md) | `unknown` | 未找到 | 0 | 0 |

## da / gating

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20260710_end2end_gate](da/gating/20260710_end2end_gate/RECORD.md) | `unknown` | 未找到 | 0 | 174 |
| [legacy_gate](da/gating/legacy_gate/RECORD.md) | `unknown` | 未找到 | 0 | 16 |

## uit / appearance

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261212_publication_pt_rd_s43](uit/appearance/20261212_publication_pt_rd_s43/README.md) | `completed` | [results/summary.json](uit/appearance/20261212_publication_pt_rd_s43/results/summary.json) | 1 | 6 |
| [20261212_publication_pt_rd_s44](uit/appearance/20261212_publication_pt_rd_s44/README.md) | `completed` | [results/summary.json](uit/appearance/20261212_publication_pt_rd_s44/results/summary.json) | 1 | 6 |
| [20261030_uit_4block_gl192_retry2_s42](uit/appearance/20261030_uit_4block_gl192_retry2_s42/README.md) | `completed` | 未找到 | 2 | 1 |
| [20261030_uit_4block_gl768_retry2_s42](uit/appearance/20261030_uit_4block_gl768_retry2_s42/README.md) | `completed` | 未找到 | 2 | 1 |
| [20261030_uit_4block_plain_retry2_s42](uit/appearance/20261030_uit_4block_plain_retry2_s42/README.md) | `completed` | 未找到 | 2 | 1 |
| [20261030_uit_gl192_dense128_rank2_retry2_s42](uit/appearance/20261030_uit_gl192_dense128_rank2_retry2_s42/README.md) | `completed` | 未找到 | 2 | 1 |
| [20261030_uit_gl192_dense128_retry2_s42](uit/appearance/20261030_uit_gl192_dense128_retry2_s42/README.md) | `completed` | 未找到 | 2 | 1 |
| [20261101_uit_45ep_12block_dense512_retry2_s42](uit/appearance/20261101_uit_45ep_12block_dense512_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261101_uit_45ep_4block_dense512_retry2_s42](uit/appearance/20261101_uit_45ep_4block_dense512_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261101_uit_45ep_4block_gl192_dense512_retry2_s42](uit/appearance/20261101_uit_45ep_4block_gl192_dense512_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261101_uit_45ep_4block_gl768_dense512_retry2_s42](uit/appearance/20261101_uit_45ep_4block_gl768_dense512_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261101_uit_45ep_gl192_dense128_rank2_retry2_s42](uit/appearance/20261101_uit_45ep_gl192_dense128_rank2_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261101_uit_45ep_gl192_dense128_retry2_s42](uit/appearance/20261101_uit_45ep_gl192_dense128_retry2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v0_rd_s12_t4_h512_s42](uit/appearance/20261104_variant_matrix_v0_rd_s12_t4_h512_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v1_rd_s4_t12_h512_s42](uit/appearance/20261104_variant_matrix_v1_rd_s4_t12_h512_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v2_rd_s4_t12_gl768_h512_s42](uit/appearance/20261104_variant_matrix_v2_rd_s4_t12_gl768_h512_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v3_rd_s4_t12_gl192_h512_s42](uit/appearance/20261104_variant_matrix_v3_rd_s4_t12_gl192_h512_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v4_rd_s4_t12_gl192_h128_s42](uit/appearance/20261104_variant_matrix_v4_rd_s4_t12_gl192_h128_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261104_variant_matrix_v5_rd_s4_t12_gl192_h128_qr2_s42](uit/appearance/20261104_variant_matrix_v5_rd_s4_t12_gl192_h128_qr2_s42/README.md) | `completed` | 未找到 | 1 | 6 |
| [20261120_formal_lllg_hap_rd_lite_s42](uit/appearance/20261120_formal_lllg_hap_rd_lite_s42/README.md) | `completed` | 未找到 | 1 | 7 |
| [20261120_formal_lllg_hap_rd_lite_s43](uit/appearance/20261120_formal_lllg_hap_rd_lite_s43/README.md) | `completed` | 未找到 | 1 | 7 |
| [20261120_formal_lllg_hap_rd_lite_s44](uit/appearance/20261120_formal_lllg_hap_rd_lite_s44/README.md) | `completed` | 未找到 | 1 | 7 |
| [20261127_formal_lllg_hap_rd_lite_per_q_s42](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s42/README.md) | `completed` | [results/summary.md](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s42/results/summary.md) | 1 | 7 |
| [20261127_formal_lllg_hap_rd_lite_per_q_s43](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s43/README.md) | `completed` | [results/summary.md](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s43/results/summary.md) | 1 | 7 |
| [20261127_formal_lllg_hap_rd_lite_per_q_s44](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s44/README.md) | `completed` | [results/summary.md](uit/appearance/20261127_formal_lllg_hap_rd_lite_per_q_s44/results/summary.md) | 1 | 7 |
| [20261120_formal_lllg_hap_rd_s42](uit/appearance/20261120_formal_lllg_hap_rd_s42/README.md) | `completed` | 未找到 | 1 | 7 |
| [20261120_formal_lllg_hap_rd_s43](uit/appearance/20261120_formal_lllg_hap_rd_s43/README.md) | `completed` | 未找到 | 1 | 7 |
| [20261120_formal_lllg_hap_rd_s44](uit/appearance/20261120_formal_lllg_hap_rd_s44/README.md) | `completed` | 未找到 | 1 | 7 |

DA 热力图及配套视频位于 `Visualization/da/<模型>/heatmap/`，见 [输出说明](../Visualization/README.md)。

DA 正式 HAP-RD-Lite 的独立 Q 实验副本与共享 Q 归档见 [publication 索引](../ablation/da/publication/lite_per_q_summary.md)。

旧路径请查 [迁移表](../docs/MIGRATION_MAP.csv)；跨分支历史见 [历史索引](../docs/LEGACY_EXPERIMENTS.md)。

## Ins / appearance

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261207_official5_match_pt_rd_s42](Ins/appearance/20261207_official5_match_pt_rd_s42/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_s42](Ins/appearance/20261207_official5_match_hap_rd_s42/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_lite_q4_s42](Ins/appearance/20261207_official5_match_hap_rd_lite_q4_s42/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_pt_rd_s43](Ins/appearance/20261207_official5_match_pt_rd_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_s43](Ins/appearance/20261207_official5_match_hap_rd_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_lite_q4_s43](Ins/appearance/20261207_official5_match_hap_rd_lite_q4_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_pt_rd_s44](Ins/appearance/20261207_official5_match_pt_rd_s44/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_s44](Ins/appearance/20261207_official5_match_hap_rd_s44/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_match_hap_rd_lite_q4_s44](Ins/appearance/20261207_official5_match_hap_rd_lite_q4_s44/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_pt_rd_s42](Ins/appearance/20261207_official5_fulltrain_pt_rd_s42/README.md) | `completed` | [results/summary.json](Ins/appearance/20261207_official5_fulltrain_pt_rd_s42/results/summary.json) | 1 | 100 |
| [20261207_official5_fulltrain_hap_rd_s42](Ins/appearance/20261207_official5_fulltrain_hap_rd_s42/README.md) | `completed` | [results/summary.json](Ins/appearance/20261207_official5_fulltrain_hap_rd_s42/results/summary.json) | 1 | 100 |
| [20261207_official5_fulltrain_hap_rd_lite_q4_s42](Ins/appearance/20261207_official5_fulltrain_hap_rd_lite_q4_s42/README.md) | `completed` | [results/summary.json](Ins/appearance/20261207_official5_fulltrain_hap_rd_lite_q4_s42/results/summary.json) | 1 | 100 |
| [20261207_official5_fulltrain_pt_rd_s43](Ins/appearance/20261207_official5_fulltrain_pt_rd_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_hap_rd_s43](Ins/appearance/20261207_official5_fulltrain_hap_rd_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_hap_rd_lite_q4_s43](Ins/appearance/20261207_official5_fulltrain_hap_rd_lite_q4_s43/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_pt_rd_s44](Ins/appearance/20261207_official5_fulltrain_pt_rd_s44/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_hap_rd_s44](Ins/appearance/20261207_official5_fulltrain_hap_rd_s44/README.md) | `cancelled` | 未生成 | 1 |  |
| [20261207_official5_fulltrain_hap_rd_lite_q4_s44](Ins/appearance/20261207_official5_fulltrain_hap_rd_lite_q4_s44/README.md) | `cancelled` | 未生成 | 1 |  |

## Ins / aggregation

| 实验或实验组 | 状态 | 结果证据 | 脚本数 | 本地权重数 |
|---|---|---|---:|---:|
| [20261208_rdppscore_yoke_hap_rd_lite_q4_s42](Ins/aggregation/20261208_rdppscore_yoke_hap_rd_lite_q4_s42/README.md) | `completed` | [metrics.json](Ins/aggregation/20261208_rdppscore_yoke_hap_rd_lite_q4_s42/results/metrics.json) | 1 |  |
| [20261208_rdppscore_yoke_hap_rd_lite_q4_s43](Ins/aggregation/20261208_rdppscore_yoke_hap_rd_lite_q4_s43/README.md) | `completed` | [metrics.json](Ins/aggregation/20261208_rdppscore_yoke_hap_rd_lite_q4_s43/results/metrics.json) | 1 |  |
