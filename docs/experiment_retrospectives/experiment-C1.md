# Experiment C1：简短 Vacuoles 提示（全五类训练）

**状态：训练、生成、计算评价与抽样视觉检查已完成；专家盲评未完成。** 更新：2026-12-23 UTC。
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

## 4. 实际训练结果

- Job `1805434` 在 A6000 完成，退出码 0，耗时约 4 小时 44 分。
- 按 6,158 张 train、1,028 张 validation、10 epochs 完成 61,580 updates；test 未读入，LoRA 从 SD2.1 基础模型独立初始化，没有加载 A/B adapter。
- 最终选 epoch 10 / step 61,580；全 validation 固定噪声平均去噪损失 **0.119135965**。这只是 checkpoint 选择指标。
- 最终 checkpoint：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC1-short/1805434/run/cytodiff_output/matek/shot6158_seed0_tpl1/lr0.0001_epoch10/dataset-wise/checkpoint-61580/`。

## 5. 生成与计算评价

- Job `1808620` 成功生成 C1-YES 和 C1-NO 各 926 张；两组共用 seeds 2026–2951、512×512、25 steps、guidance 7.5。未读取测试集。
- 独立五类分类器把 C1-YES 的 926/926 张判为 Monocyte；C1-NO 中 922/926 判 Monocyte，4 张判为 Lymphocyte。
- 独立 Vacuoles ResNet18 只用真实 MO train 828 张训练、validation 146 张选 epoch/阈值。选 epoch 13，validation balanced accuracy 93.24%、macro-F1 92.41%，阈值 0.43。真实 MO test 445 张（NO 242、YES 203）上 accuracy **86.97%**、macro-F1 **86.91%**、balanced accuracy **87.06%**。混淆矩阵（行是真实 NO/YES，列是预测 NO/YES）：`[[208,34],[24,179]]`。分类器仍会误判，生成图的概率不能当作专家真值。
- 按该分类器，C1-YES 中预测 YES **99.57%**（921/926）；C1-NO 中预测 YES **17.39%**（161/926）；`ΔP = 0.8218`。相同 seed 配对的平均 YES 概率差 **0.7850**，预测类别切换率 **82.18%**。
- FID/KID 对照同一 445 张真实 Monocyte test（Inception-v3 2,048 维；KID subset 400、50 subsets）：C1-YES **89.60 / 0.10925 ± 0.00181**；C1-NO **86.58 / 0.10731 ± 0.00215**。这些是对混合 YES/NO test 分布的辅助比较，不是生物学真实性分数。

## 6. 抽样视觉检查

对每个条件抽查 4 张固定随机样本和 4 张评价器低置信度样本，共 16 张 C1 图。YES 样本大多能看到位于浅蓝紫色胞质中的圆形浅色空泡；NO 样本通常少一些，但仍有图像出现明显空泡样圆点，这与 17.39% 的 NO→YES 分类比例相符。抽查图像整体呈单个 Monocyte 样外观，细胞核和胞质有变化；能看到个别游离紫色小结构和大小/形状异常。该抽查不是全量复核，也不是专家盲评。

VS Code 本地抽查页：`artifacts/expC/generated-images/visual-review/C1-YES-visual-check.png`、`C1-NO-visual-check.png`。

## 7. 问题处理与结论边界

- YAML 会把未加引号的 `yes`/`no` 当成布尔值；为配置值加引号后重新构造 prompt 清单。
- CytoDiff 上游 15 类 loader 与 WBCAtt+ 五类不一致；在 C runner 进程内适配类别映射，没有改上游源文件。
- 首次空泡评价器作业因临时目录过长引发 `AF_UNIX path too long`，在训练轮次开始前停止；将评价作业的临时目录改为节点本地短路径后，job `1808965` 成功完成。最终评价 job `1808986` 也成功。
- C1 的分类器 YES/NO 区分明显，但不能只凭分类器确认每张图的真实空泡结构。模型在 NO prompt 下仍有约 17% 被评价器判为 YES；视觉抽查也看到少量类似例子。
- 尚无血液学专家盲评或可靠的生成图分割测量；不能据此声称细胞结构完全正确或所有非目标形态稳定。

生成目录：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC1-generation/1808620/c1/`。最终评价 JSON：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expC-final-evaluation/1808986/run/expC_final_evaluation.json`。
