# InsPLAD Yoke Suspension · HAP-RD-Lite · seed 43

固定官方完整划分和原实验的第 200 轮权重，在同一批 1,256 张图上对照原 `publication_match` 和 RD++ 原版的图像评分步骤。唯一变量为误差聚合规则。

RD++ 对照对 12 层的逐 patch 余弦误差图分别做双线性插值，`align_corners=True`，再逐像素相加。以 sigma=4 像素的高斯核平滑，取图内峰值作为图像分数。分数越高越异常。推理仅使用 RGB，标签用于图像级 AUROC、AP 和 5% 误报率以内的召回率。原 match 的逐图分数必须复现。保存配对逐图 CSV 和指标 JSON。

本实验为 Yoke 的事后诊断。权重、清单和评分参数在推理前固定。 [RD++ 原版实现](https://github.com/tientrandinh/Revisiting-Reverse-Distillation/blob/main/utils/utils_test.py)

## 结果

固定权重下，原评分 AUROC 为 74.80%，RD++ 评分为 74.17%，变化 -0.63 个百分点。两个种子的平均值分别为 74.54% 和 74.00%。这组实验支持保留原评分，且仅检验了固定 HAP-RD-Lite 权重上替换聚合规则的效果。

[配对逐图分数](results/scores.csv) · [评测指标与输入指纹](results/metrics.json)
