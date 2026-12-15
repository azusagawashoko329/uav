# DA · gl_glll_gelumlp · Grouped 分卡续跑 · seed 42

接续[原训练](../20261215_grouped_chain_gl_glll_gelumlp_s42/README.md)中尚未开始的 Crossroads 和 Farmland，按场景从头训练。原进程保留 Railway、Solar、Vehicle、Highway 和 Bike。两批独立存放。沿用第 30 轮 native、原始结构、三帧局部对齐和四个可学习系数。每轮中心帧顺序和划分与 HAP-RD Grouped 核对。仅改变场景调度、设备和显存上限。

按测试同名 .npy 读取标签，1 表示异常，分数越大越异常。场景内合并全部视频帧计算 AUC×100 和离散 EER。此处 summary 只汇总两个场景。使用 `python scripts/da_grouped_chain_report.py` 按[全链方案](../../../../docs/DA_GROUPED_CHAIN_SEED42.md)合并七个场景并等权比较。单种子且 GPU 型号不同，可能存在浮点差异。进度见 [record.json](record.json)。
