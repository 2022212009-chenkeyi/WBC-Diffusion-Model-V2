# Experiment C2：视觉定义 Vacuoles 提示（全五类训练）

**当前状态：训练进行中，尚无生成图和最终结果。** 最近一次记录：2026-12-21 UTC；Slurm job `1805435`，运行在 `gpu-a6000-1`。  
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

## 4. 当前运行事实（还不是结果）

- Job：`1805435`；状态：RUNNING；申请 1 张 A6000、4 CPU、22 GB、最长 2 天。
- 已通过数据与配置装载：train 6,158、validation 1,028；五类样本数正确；metadata 记录 test 未读取、fresh LoRA、没有加载 A/B checkpoint。
- 2026-12-21 UTC 最新日志约到 **2,164 / 61,580 steps（约 3.5%）**。当前 train loss 是逐 batch 噪声目标，不能当作最终模型质量或 vacuole 控制指标。
- 日志：`/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC2-visual-1805435.out` 与 `.err`。
- 输出：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-visual-definition/1805435/run/`。

## 5. 预定评价与尚缺内容

训练后由完整 validation 选择 checkpoint，再生成 C2 YES/NO 图。评价器应在真实 Monocyte train 上训练、validation 上选择模型和阈值、test 上报告独立性能；生成图汇报 P(YES|prompt YES)、P(YES|prompt NO) 和两者差值 ΔP。将 C2 ΔP 与 C1 同口径比较；另报告五类分类结果、固定口径 FID/KID、same-seed 配对图、低置信度图和结构盲评。独立分类器不等同于专家结论；FID/KID 也不直接评价空泡位置或生物学合理性。

目前没有 C2 checkpoint 选择结果、生成图、属性分类结果或图像质量指标。详细结果要在训练完成及后续评价完成后追加，不能从当前进度推断视觉定义有效。
