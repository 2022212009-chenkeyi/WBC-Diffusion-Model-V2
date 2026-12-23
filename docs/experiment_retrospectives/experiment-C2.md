# Experiment C2：视觉定义 Vacuoles 提示（全五类训练）

**状态：训练、生成、计算评价与抽样视觉检查已完成；专家盲评未完成。** 更新：2026-12-23 UTC。
总方案与 A/B 背景：[A/B/C 流程复盘](experiment-retrospective-A-B-C.md)；并发预检：[C 并行准备报告](../data/experiment-c-parallel-preflight-report-2026-12-21.md)。

## 1. C2 在回答什么

C2 与 C1 用同一套数据和训练预算，唯一预定实验变化是 Monocyte Vacuoles 的文字描述更具体。目的是检验视觉定义式措辞能否提升 YES 与 NO 生成之间的差异。它不意味着细胞是否真实有空泡已经由提示词保证。

Monocyte prompt：

- YES：`A monocyte with visible cytoplasmic vacuoles, appearing as clear, round, bubble-like structures within the cytoplasm.`
- NO：`A monocyte without visible cytoplasmic vacuoles, with no visible clear, round, bubble-like structures within the cytoplasm.`

“clear, round, bubble-like” 是本实验加入的视觉描述，不应误写为官方标签的逐字定义。非 Monocyte prompt 与 C1 完全相同。

## 2. 数据和训练设计

与 C1 完全共用冻结数据划分：10,298 原始行、排除 14 个精确重复、10,284 保留；train 6,158、validation 1,028、test 3,098。C2 训练完整五类，类别 train 数：Basophil 739、Eosinophil 1,871、Lymphocyte 736、Monocyte 828、Neutrophil 1,984。Monocyte vacuole train YES/NO 为 388/440；validation 62/84；test 203/242。训练/选择阶段不读取 test。

固定 SD2.1 snapshot 与 CytoDiff revision；fresh LoRA、rank 16、训练 U-Net 和文本编码器、512 resolution、batch 1、FP16、seed 2026、AdamW 学习率 `1e-4`、cosine scheduler、100 warmup steps、10 epochs / 61,580 updates。计划生成 C2-YES、C2-NO 各 926 张，使用与 C1 相同的 seeds 2026–2951、25 steps、guidance 7.5。

## 3. 预检和实现问题

C2 共用 C runner，但其 prompt manifest 是独立文件，训练映射从 C2 自己的清单建立。已核对 C1/C2 样本 ID 与属性标签相同，非 Monocyte prompt 一致，所有 prompt 不超过 CLIP 77-token 限制；模型路径和 revision 相同。训练入口运行时把上游 15 类 loader 映射为 WBCAtt+ 五类，不编辑第三方源文件。

准备阶段处理了 YAML yes/no 被解释为布尔值的问题，为标签加引号后重新构建清单。也修正了训练入口测试集引用和缓存/输出目录隔离问题。当前启动日志有配置字段使用默认值、CLIP 模型配置类型提示，但训练成功进入迭代，没有看到因此终止的错误；要等最终退出码、checkpoint 与验证记录再确认是否完整成功。

## 4. 实际训练结果

- Job `1805435` 在 A6000 完成，退出码 0，耗时约 4 小时 46 分。
- 使用 6,158 张 train、1,028 张 validation，完成 10 epochs / 61,580 updates；test 未读入。LoRA 从 SD2.1 基础模型独立初始化，没有加载 A/B adapter。
- 最终选 epoch 10 / step 61,580；全 validation 固定噪声平均去噪损失 **0.119151084**。这只是 checkpoint 选择指标。
- 最终 checkpoint：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-visual-definition/1805435/run/cytodiff_output/matek/shot6158_seed0_tpl1/lr0.0001_epoch10/dataset-wise/checkpoint-61580/`。

## 5. 生成与计算评价

- Job `1808621` 成功生成 C2-YES 和 C2-NO 各 926 张；两组共用 seeds 2026–2951、512×512、25 steps、guidance 7.5。
- 独立五类分类器把 C2-YES 的 926/926 张判为 Monocyte；C2-NO 中 922/926 判 Monocyte，4 张判为 Lymphocyte。
- Vacuoles 分类器选 epoch 13，validation balanced accuracy 93.24%、macro-F1 92.41%，阈值 0.43。真实 MO test accuracy **86.97%**、macro-F1 **86.91%**、balanced accuracy **87.06%**（NO 208/242、YES 179/203 判对；混淆矩阵 `[[208,34],[24,179]]`）。评价器不是专家真值。
- C2-YES 中预测 YES **100.00%**（926/926）；C2-NO 中预测 YES **23.22%**（215/926）；`ΔP = 0.7678`。相同 seed 配对的平均 YES 概率差 **0.7579**，预测类别切换率 **76.78%**。
- FID/KID 对照同一 445 张真实 Monocyte test（Inception-v3 2,048 维；KID subset 400、50 subsets）：C2-YES **91.95 / 0.11265 ± 0.00199**；C2-NO **79.45 / 0.09369 ± 0.00193**。这是与 YES/NO 混合 test 分布的辅助比较，不直接衡量空泡是否正确。

## 6. 抽样视觉检查

对每个条件抽查 4 张固定随机样本和 4 张评价器低置信度样本，共 16 张 C2 图。YES 组多数可见胞质中的圆形浅色空泡；NO 组整体空泡较少，但存在一些空泡样结构和分类器误报。抽查图整体呈单个 Monocyte 样细胞，有细胞核形状和染色纹理变化，也可见个别小的游离紫色结构。该抽查规模有限，不是专家盲评。

VS Code 本地抽查页：`artifacts/expC/generated-images/visual-review/C2-YES-visual-check.png`、`C2-NO-visual-check.png`。

## 7. 问题处理与结论边界

- YAML 的 yes/no 解析、五类 loader 适配、测试集隔离和并行缓存目录问题均在正式运行前修正。
- 首次空泡评价器作业因临时目录过长在训练前停止；改用节点本地短 TMPDIR 后重跑成功。C2 生成与最终评价均正常完成。
- 与 C1 相比，视觉定义让 C2 的 YES 组预测 YES 略高（100% 对 99.57%），但 C2 的 NO 组误报也更高（23.22% 对 17.39%），所以总的 YES/NO 分离度较低。
- FID/KID 并非显微图像专用指标；没有专家盲评，也没有可靠的生成图分割真值。结果不能证明详细提示更逼真或在生物学上更正确。

生成目录：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-generation/1808621/c2/`。最终评价 JSON：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC-final-evaluation/1808986/run/expC_final_evaluation.json`。
