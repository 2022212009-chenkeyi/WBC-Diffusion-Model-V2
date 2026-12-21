# Experiment C1：简短 Vacuoles 提示（全五类训练）

**当前状态：训练进行中，尚无生成图和最终结果。** 最近一次记录：2026-12-21 UTC；Slurm job `1805434`，运行在 `gpu-a6000-1`。  
总方案与 A/B 背景：[A/B/C 流程复盘](experiment-retrospective-A-B-C.md)；并发预检：[C 并行准备报告](../data/experiment-c-parallel-preflight-report-2026-12-21.md)。

## 1. C1 在回答什么

C1 使用 Monocyte Vacuoles 的简短句式，和 C2 的视觉定义句式比较。C1 不是只训练 Monocyte：它用完整 WBCAtt+ 五类 train，目标生成时重点观察 Monocyte。C1 之后会从自己的 checkpoint 生成 YES/NO 两组图。

Monocyte prompt：

- YES：`A monocyte with cytoplasmic vacuoles.`
- NO：`A monocyte without cytoplasmic vacuoles.`

其它四类根据每张真实图的 vacuole yes/no 标签生成相应类别句子；不能把标签缺失直接视作 no。C1 与 C2 在非 Monocyte prompt、数据和训练参数上相同。

## 2. 数据和训练设计

冻结清单共有 10,298 行；按既定精确重复图 QC 去除 14 行，保留 10,284。C1 训练只使用 train 6,158 张；validation 1,028 张选 checkpoint；test 3,098 张不参与训练和选择。类别数：Basophil 739、Eosinophil 1,871、Lymphocyte 736、Monocyte 828、Neutrophil 1,984。

Monocyte Vacuoles 分布：train YES 388 / NO 440；validation 62 / 84；test 203 / 242。模型：固定 SD 2.1 snapshot + CytoDiff LoRA，rank 16，U-Net 和文本编码器 LoRA，512×512、FP16、batch 1、seed 2026、AdamW `1e-4`、cosine + 100 warmup、10 epochs，共 61,580 updates。validation 使用全 1,028 张并按 checkpoint 规则评价。

训练后计划生成 C1-YES 和 C1-NO 各 926 张；seed 2026–2951；25 inference steps、guidance 7.5。它们会与 C2 相同 seed 的图片配对比较。

## 3. 准备时发现的问题与解决

1. **CytoDiff 自带类别清单不匹配。** 原有 `matek` 类表是 15 类而 WBCAtt+ 为 5 类。C runner 在进程内将 loader 类别映射改为 WBCAtt+ 五类，不改第三方训练源文件。
2. **不同图需要不同标签 prompt。** 复用 B 的 per-image prompt 映射模式，生成 train/validation 图片 ID 到 prompt 的映射。
3. **YAML 对 yes/no 的特殊解析。** 未加引号时会被解析为布尔值，造成 prompt 构建检查失败。给配置标签和映射 key 加引号后，提示词清单成功生成。
4. **训练入口测试集隔离检查。** 修正了训练 metadata 中对未装载 test prompt 的错误引用；正式 runner 只读取 train/validation。预检确认 `test_split_read=false`。
5. **输出根目录与缓存目录冲突风险。** 把训练 run 放在各 job 根目录下的 `run/`，缓存放在不同 job 的独立子目录；另隔离 HF、Torch、CUDA、Triton 和临时缓存。
6. 启动日志出现若干模型配置字段采用默认值、CLIP 配置兼容性提示。训练仍正常启动，未见阻断错误；这些提示会保留在问题记录中，最终需结合完整退出码与 checkpoint 状态确认。

## 4. 当前运行事实（还不是结果）

- Job：`1805434`；状态：RUNNING；申请 1 张 A6000、4 CPU、22 GB、最长 2 天。
- 数据 loader 已识别 6,158 train、1,028 validation；五类分布与冻结清单一致。metadata 明确 test 未读取、独立 fresh LoRA、没有加载 A/B adapter。
- 2026-12-21 UTC 最新日志约到 **2,164 / 61,580 steps（约 3.5%）**。这是训练进度，不是验证成绩或生成质量结论。
- 日志：`/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/wbc-expC1-short-1805434.out` 与 `.err`。
- 输出：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC1-short/1805434/run/`。

## 5. 预定评价与尚缺内容

训练完成后，根据 1,028 张 validation 的固定噪声去噪损失选择 checkpoint。生成后用独立五类分类器检查 Monocyte 比例；需要新建真实图 Vacuoles 二分类器（Monocyte train 828 训练、validation 146 选模型/阈值、test 445 最终评价），再报告真实测试指标与生成 YES/NO 比例。FID/KID 使用固定设置、Monocyte held-out test 作参考（KID subset 400）；人工看随机、低置信度及 same-seed 配对图，检查 vacuoles 是否位于胞质、核形态与整体 Monocyte 是否合理。

目前 C1 没有 checkpoint 选择结果、生成图、分类器评价、FID/KID 或盲评结果。不能把 prompt 或正在训练的模型描述成已经实现空泡控制。
