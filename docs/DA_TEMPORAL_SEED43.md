# DA 阶段二 · seed 43

复现实验沿用 [seed 42 的分组时序联合训练](DA_GROUPED_CHAIN_SEED42.md)以及 [HAP-RD 三个训练对照](DA_TEMPORAL_JOINT_SEED42.md)。重点核对 LLLG 中 Gate 与 GELU 的相对表现、C 到 D、F2 到独立 Q Lite 及 PT-RD 到 HAP-RD 的方向。seed 43 是看过历史单帧结果后选择的补充验证，应与 seed 42 配对展示。未启用梯度隔离或新的时序损失。

| 任务组 | 每场景独立训练的版本 |
|---|---|
| hap | HAP-RD Grouped、LLLG+GELU Grouped、HAP-RD Single、Fixed、Shared |
| main | PT-RD、B、C、D |
| gl | GGGG+Gate、GLLL+Gate、GLLL+GELU、LLLL+Gate、LLLL+GELU |
| lite | F1、F2、Lite Q4 |

D 同时代表 GGGG+GELU，HAP-RD 代表 LLLG+Gate。每组复用一个冻结的 DINOv3 教师，学生、瓶颈、时序参数与优化器独立。每场景重新设 seed 43，使用相同初始化随机数起点。每 16 帧切块打乱，微批 32，累积两次，AdamW 和 OneCycleLR，FP32，30 轮。七场景每轮中心帧的顺序与预生成的 [210 个哈希](../experiments/da/aggregation/20261216_temporal_joint_hap_rd_s43/orders.json) 一一核对。训练数据划分指纹与原单帧记录对照，测试评测使用视频内全部帧并核验逐帧标签。

每个场景按训练时的系数汇报 native，并用同权重补算 single、fixed。线上部署需留一帧前瞻。原单帧历史权重的采样不同，同采样对照仅覆盖 HAP-RD。每个版本的七场景等权宏平均在该版本最后一个任务结束后写入 results/summary.json。

## 调度及复现

从计划提交的干净工作树启动。DMAD 环境中设置 OMP_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1 及 HF_HUB_OFFLINE=1。结果目录与源码工作树分开，使用尚未运行过的计划目录。示例命令在结果仓库根目录执行，S 指向干净源码工作树。

```bash
jobs=(experiments/da/aggregation/20261216_temporal_joint_*_s43)
nohup setsid python -u "$S/${jobs[0]}/scripts/run.py" "$PWD" "${jobs[@]}" </dev/null >/tmp/da43-joint.log 2>&1 &
```

共 28 个场景任务组，119 个场景模型。两张卡共用一个队列，每卡最多一个活动任务组，完成训练和评测后按可用显存取下一个。先跑 Vehicle 的 hap 和 main，再按帧数与任务组估计开销从大到小调度。单卡空闲显存至少 26,112 MiB 才启动，PyTorch 显存分配上限为该卡的 45%。每组使用独立进程，已启动组失败时保留日志并继续其他任务。各实验 record.json 的 runs[0].scene_jobs 记录实际卡号、命令、返回码和时间，逐轮轨迹在 results/*_trajectory.json。协调进程仅负责调度与归档，单个工作进程仅写入本场景文件。
