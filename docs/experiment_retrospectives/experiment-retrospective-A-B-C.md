# Experiment A、B 与 C：实验流程复盘

更新时间：2026-12-21 UTC  
用途：记录已完成的 A/B 实验，以及正在执行的 C 实验设计。实验结果以仓库 `docs/experiment_log.md` 和各自 run metadata 为准。

## 先看三项实验之间的关系

- **A：类别控制基线。** 给模型一个细胞类别条件，检查它能否生成指定类别的白细胞图像。
- **B：形态属性控制试验。** 在 A 的嗜酸性粒细胞基础上增加 `cell_size=big/small`，观察改属性提示是否能改变生成图像。
- **C：全类别训练和 Vacuoles 提示措辞对照。** 使用全部五种白细胞类别训练，重点观察单核细胞的细胞质空泡 YES/NO；对比简短和带视觉定义的两套措辞。

A/B/C 都使用 CytoDiff 的 Stable Diffusion 2.1 + LoRA 路线，不继续 DDPM。A/B 是嗜酸性粒细胞的小规模类别与属性研究；C 扩展到完整五类数据，并把目标改成 Monocyte 的 cytoplasm vacuoles。

## Experiment A：按细胞类别生成嗜酸性粒细胞

### 研究问题

当提示指定 Eosinophil 时，CytoDiff 微调模型能否生成被识别为 Eosinophil 的图像？生成图像的整体分布与真实嗜酸性粒细胞是否接近，图像结构是否看起来合理？

### 数据与防止泄漏

使用已下载的 WBCAtt+，未重复下载。冻结清单中可用图像共 10,284 张，来自五类白细胞；A 只使用 Eosinophil：训练 1,871 张、验证 314 张、测试 926 张。训练只读 train；每轮用 validation 选择 checkpoint；test 留到训练和生成设置固定后用于最终评估。

### 模型与训练

- 基础模型：`sd2-community/stable-diffusion-2-1-base`，固定 revision `4e63672c03103b6c636b8fb4119ba982469b2955`。
- CytoDiff 训练代码固定在 commit `2e6c6715cd82003a399d5253f9aea1af8c2764be`。
- 在 SD 2.1 的 U-Net 和文本编码器上训练 LoRA；rank 16；512×512；FP16；batch size 1；seed 2026；AdamW，学习率 1e-4；cosine 学习率计划，100 warmup steps；10 epochs，共 18,710 次 optimizer updates。
- prompt 为 `peripheral blood smear image; cell_class=Eosinophil`。所有训练图像对应同一个类别条件。
- 使用固定噪声与 timestep 对 314 张验证图进行每轮 denoising-loss 评价。最低验证损失选出 epoch 10 / step 18,710，loss 为 0.118121。这个 loss 是选择模型用的训练目标，不等于细胞真实性或生物学正确性分数。
- 正式训练 Slurm job：`1783602`，完成时间约 1 小时 29 分。

### 评价器和生成

另训练独立 ResNet18 五类分类器：随机初始化，只用真实 train 训练，validation 选模型，最后在 3,098 张 test 上评价。选中 epoch 23，真实 test 准确率 99.58%，macro-F1 99.42%；Eosinophil 子集 926 张中识别正确 925 张，召回率 99.89%。这说明分类器在该测试划分上表现强，但不证明生成图像正确。

使用 A 的 epoch 10 LoRA，固定类别 prompt，生成 926 张 Eosinophil，种子 2026–2951，推理 25 steps、guidance 7.5。独立分类器把 926/926 张都判为 Eosinophil，平均 Eosinophil 概率约 0.999995。

图像分布指标：FID 74.8407；KID 0.107585 ± 0.000307，比较 926 张生成图和 926 张真实 Eosinophil test 图，使用 Inception-v3 2,048 维特征。它们表示两组特征分布仍有距离，不是医学图像质量等级；该特征提取器也不是专门为血细胞验证的。

重复/记忆检查中，生成图内部没有完全相同的图像；与 1,871 张训练图的最近感知哈希距离为 8–22/64 bits（中位数 14）。最近邻的少量图做过非正式查看，没有发现明显的整体复制，但也不能仅靠哈希排除记忆。人工抽查还看到偶发的紫色碎片等结构问题；没有完成盲法血液学专家评审。

### A 能说明什么

A 支持“模型生成的图像与 Eosinophil 类别特征匹配，且被独立分类器稳定识别”。A 没有测试具体形态属性控制，也没有证明每张图在医学上真实、结构完整或达到专家认可。

## Experiment B：在 Eosinophil 中控制相对细胞大小

### 研究问题和设计

B 沿用 A 的 Eosinophil 类别，增加 WBCAtt+ 的 `cell_size` 条件，比较 `big` 与 `small`。数据集对 big 的定义是白细胞直径大于邻近红细胞直径的两倍；这是相对大小，不只是白细胞像素面积大。

采用**一份同时含 big 和 small 样本的训练**，而不是分别训练 big-only 和 small-only 两个生成模型。这样两个生成条件共用同一模型、同一训练数据和 checkpoint，避免训练图数量和预算不同造成混淆。训练 prompt 在 A 的前缀后加入逐图真实 `cell_size` 值，例如：

```text
peripheral blood smear image; cell_class=Eosinophil; cell_size=big
peripheral blood smear image; cell_class=Eosinophil; cell_size=small
```

### 数据和训练过程

- train：1,871 张 Eosinophil，其中 big 1,188、small 683。
- validation：314 张，用于模型选择；test 926 张不进入训练或选择。
- 为每张图生成对应 prompt。由于原版 loader 对一个类别默认使用一个 prompt，B 添加了按图像文件名映射 prompt 的适配；验证 loss 也按每张验证图的真实属性条件计算。
- SD 2.1/CytoDiff revision 与 A 相同；512×512；seed 2026；batch 1；rank 16；U-Net 与文本编码器 LoRA；FP16；AdamW 1e-4；cosine + 100 warmup；10 epochs / 18,710 updates。
- 训练作业 `1791523` 完成，选 epoch 10 / step 18,710，固定噪声 validation denoising loss 0.1181056。test 未用于训练或选 checkpoint。

训练前对 `cell_size` 评价器先做真实图验证。独立 ResNet18 使用 Eosinophil train 训练，validation 选择，选择结果在 real test 上为准确率 77.65%、macro-F1 76.59%（big F1 81.57%、small F1 71.60%）。它比 A 的类别分类器弱得多，因此生成图的大小判断必须结合其错误率解释。另用真实 mask 做的固定面积代理在 314 张 validation 上只有 60.19% accuracy、59.36% macro-F1，未达到可靠主指标标准。

### 生成与结果

从同一个 B checkpoint 分别以 big 和 small 条件生成各 926 张；两组共用 seed 2026–2951、25 inference steps、guidance 7.5。相同 seed 的 big/small 图形成配对。

- 五类分类器把两组全部 926/926 张都判为 Eosinophil。
- 大小分类器对 big prompt 生成图判为 big 的比例为 97.95%。
- 对 small prompt 生成图判为 small 的比例仅 17.17%（也就是大多数仍被判成 big）。
- 同 seed 配对后，预测为 big 的概率平均变化 0.163；只有 15.33% 配对的预测大小类别发生改变。少量配对图的非正式肉眼查看也没发现明显稳定的大小变化。
- 为整体分布比较，按预先固定的 validation 比例组成 926 张 B 混合（566 big + 360 small），与 926 张真实 Eosinophil test 图比较：FID 77.30，KID 0.11184 ± 0.00029。A 对应 FID 74.84、KID 0.1076 ± 0.0003。FID/KID 对显微图像只是粗略分布指标，不能单独判定属性控制或医学质量。

### B 能说明什么

B 说明类别条件仍然稳定，但 `cell_size` 条件控制不对称：big prompt 与评价器的 big 判定高度一致，small prompt 很弱。由于 cell-size 分类器在真实 test 上也有明显错误，97.95%/17.17% 是分类器给出的比例，不等同于专家确认的真实尺寸。现有结果不支持“模型能独立、可靠地控制大小”，同时也提示后续应改进属性编码、样本平衡或训练/评价方式，并控制非目标结构变化。

## Experiment C：全 WBCAtt+ 五类训练，比较 Vacuoles 提示定义

### 目标问题

1. 使用五类完整 train 数据是否能让模型保留更丰富的类别形态信息？
2. Monocyte 的 cytoplasmic vacuoles YES/NO 能否被生成条件区分？
3. 加入具体视觉描述，是否比简短属性词更能控制空泡？
4. 改变空泡条件时，类别和其它细胞结构是否仍保持合理？

C 是对 B 所揭示的细粒度控制不足继续追问。主目标是形态条件控制与稳定性，而不是只让分类器认出 Monocyte。

### 数据、标签和切分

复用本地已有 WBCAtt+，没有重下数据。原始表有 10,298 行；冻结 QC 保留 10,284，排除 14 张完全像素重复图。完整五类划分为 train 6,158、validation 1,028、test 3,098。train 类别数依次为 Basophil 739、Eosinophil 1,871、Lymphocyte 736、Monocyte 828、Neutrophil 1,984。

Monocyte vacuole 标签：train 388 yes / 440 no；validation 62 / 84；test 203 / 242。原始可用清单中没有空白或无效标签。其它类别也有明确 yes/no 记录；当前 C prompt builder 对每类按其真实值构造条件，没有把标签缺失当成 no。train 用于训练；validation 用于模型选择；test 保留给最终评价。

### 两个训练条件、四个生成条件

C1 和 C2 各训练一份完整模型，各自内部用 train 中逐图的 vacuole YES/NO prompt；不是训练四个模型。训练后每份模型都生成 YES 和 NO 两种条件，因此得到四组输出：C1-YES、C1-NO、C2-YES、C2-NO。

Monocyte 目标 prompt：

| 条件 | YES | NO |
|---|---|---|
| C1 简短 | `A monocyte with cytoplasmic vacuoles.` | `A monocyte without cytoplasmic vacuoles.` |
| C2 视觉定义 | `A monocyte with visible cytoplasmic vacuoles, appearing as clear, round, bubble-like structures within the cytoplasm.` | `A monocyte without visible cytoplasmic vacuoles, with no visible clear, round, bubble-like structures within the cytoplasm.` |

非 Monocyte 类别使用类别名和对应的真实 vacuole 标签；两种训练中这部分措辞完全一样。如此 C1/C2 的主要实验差异是 Monocyte 的描述详细程度。

视觉定义中的 “clear, round, bubble-like” 是本实验加入的提示词扩展，不是把 WBCAtt+ 官方标注原句照搬过来。该词可能让模型学到特定外观，也可能使措辞超出标注实际覆盖范围，评价时需要单独讨论。

### C 训练设置与独立性

- 与 A/B 一样采用 SD 2.1 + CytoDiff LoRA，固定同一 SD2.1 snapshot 和 CytoDiff source commit。
- C1/C2 都从基础模型独立初始化 LoRA，不加载 A/B 或对方 checkpoint；两个作业使用同一个 seed（2026）、同样的训练配置、完整 train 数据与 validation 选择规则。
- 512×512、rank 16、U-Net/text encoder LoRA、batch 1、FP16、AdamW 1e-4、cosine + 100 warmup、10 epochs。每份训练约 61,580 optimizer updates（6,158 train × 10 epochs）。
- 当前 prompt tokenizer 检查在 CLIP 的 77-token 限制内；C1/C2 非 Monocyte prompts 相同。
- 训练任务输出、checkpoint、运行状态、日志、临时目录和模型缓存均独立。模型 snapshot 只读并离线加载。
- C 训练 checkpoint 计划由全体 1,028 张 validation 的固定噪声去噪损失选择。Test 不进入训练或 checkpoint 选择。

### C 生成、评价与结果

C1/C2 各生成 YES、NO 926 张，四组都使用 seeds 2026–2951、512×512、25 steps、guidance 7.5。独立类别评价器对 YES 两组全部判 Monocyte；NO 两组各 922/926 判 Monocyte，4 张判为 Lymphocyte。

独立空泡评价器在真实 MO train 828 张训练、validation 146 张选 checkpoint 和阈值；选 epoch 13，validation macro-F1 92.41%、balanced accuracy 93.24%，阈值 0.43。它在独立真实 MO test 445 张上的 accuracy 86.97%、macro-F1 86.91%、balanced accuracy 87.06%；真实 test 混淆矩阵（NO/YES 行，NO/YES 列）为 `[[208,34],[24,179]]`。因此生成图分类率仍是有误差的评价器估计。

| 条件 | 生成图被判 YES 的比例 | 平均 YES 概率 | 相对条件的 FID | KID |
|---|---:|---:|---:|---:|
| C1-YES | 99.57% | 0.9857 | 89.60 | 0.10925 ± 0.00181 |
| C1-NO | 17.39% | 0.2006 | 86.58 | 0.10731 ± 0.00215 |
| C2-YES | 100.00% | 0.9942 | 91.95 | 0.11265 ± 0.00199 |
| C2-NO | 23.22% | 0.2363 | 79.45 | 0.09369 ± 0.00193 |

FID/KID 都使用同一批 445 张真实 MO test 作参考，Inception-v3 2,048 维，KID subset 400 / 50 subsets。各生成条件与真实 test 的 YES/NO 混合比例不同，因此这些数值只能作为辅助的分布差异指标，不能当作单独的图像质量或医学真实性评分。

目标条件分离度 `ΔP=P(YES|prompt YES)-P(YES|prompt NO)`：C1 **0.8218**，C2 **0.7678**。C2 的 YES 组略高，但 NO 组误报也更多；净分离度反而比简短提示低约 5.4 个百分点。平均 YES 概率配对差为 C1 0.7850、C2 0.7579。结果不支持“加入视觉定义后整体可控性提高”。

对每个条件抽查 4 张随机和 4 张低置信度图，共 32 张。YES 图普遍出现胞质内圆形浅色空泡样结构；NO 图仍有部分空泡样结构，尤其是评价器误判的例子。抽查中整体常见一个 Monocyte 样细胞和周围 RBC 样细胞，也可见少量游离紫色结构及形态变化。它是有限的非专家查看，不是盲法血液学评审；没有可靠的生成图语义分割结果，所以不能声称其他形态属性均被稳定保持。

运行作业：训练 C1 `1805434`、C2 `1805435`；生成 C1 `1808620`、C2 `1808621`；空泡评价器 `1808965`；最终评价 `1808986`。首个评价器 job `1808622` 因 Unix socket 临时路径过长、在训练开始前停止；将评价任务 TMPDIR 改到节点本地短路径后重跑成功。最终报告 JSON 位于 `/projects/keyi005ssd/WBCDiffusion-v2-runs/expC-final-evaluation/1808986/run/expC_final_evaluation.json`。

## 当前整体结论和边界

- A：对 Eosinophil 的**类别生成**结果强；细胞结构与医学合理性仍没有充分证据。
- B：类别保持强，但 `small` 条件控制差；说明类内细粒度属性不能因类别识别准确就视为已控制。
- C：四组生成图和计算评价均完成。两种措辞都有明显 YES/NO 区分；C1 简短措辞的 `ΔP` 较高（0.8218 对 0.7678），视觉定义词并未提高净分离度。C2 的 YES 组稍高、NO 误报更多。生成图类别与 Monocyte 高度一致，但属性分类器在真实 test 上准确率为 86.97%，仍有误差；有限视觉检查看到部分 NO 图出现空泡样结构。没有专家盲评和可靠生成图分割，因此生物学合理性与非目标形态稳定性仍未被完全验证。

## 相关记录

- A/B 完整时间线和数值：[experiment_log.md](../experiment_log.md)
- B 审计及方案：[experiment-b-pretraining-audit-2026-12-15.md](../data/experiment-b-pretraining-audit-2026-12-15.md)
- C 数据/代码审计：[experiment-c-pretraining-audit-2026-12-21.md](../data/experiment-c-pretraining-audit-2026-12-21.md)
- C 并行脚本和资源审查：[experiment-c-parallel-preflight-report-2026-12-21.md](../data/experiment-c-parallel-preflight-report-2026-12-21.md)
