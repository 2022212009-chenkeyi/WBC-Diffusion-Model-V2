# WBCDiffusion：研究目标与下一阶段实验执行计划

> **文档用途：** 本文是 WBCDiffusion 项目的当前研究说明（Research
> Brief + Experiment Plan），供研究者和 Codex
> 共同理解项目背景、研究问题、数据、实验路线、代码任务和执行边界。\
> **当前状态：**
> 研究设计与文献初步梳理阶段；尚不能假定数据审计、CytoDiff 迁移、DDPM
> 训练或形态控制实验已经完成。\
> **核心原则：**
> 先建立可复现的数据与生成基线，再用对照实验检验形态条件是否真正有效；不要在证据不足时宣称模型已经实现独立形态控制或生物学一致性。

------------------------------------------------------------------------

## 1. 项目概况

### 1.1 项目名称

**WBCDiffusion --- Morphology-Conditioned White Blood Cell Image
Generation**

研究方向属于 Medical AI / Medical Image Processing / Generative
Models，聚焦外周血涂片（peripheral blood smear, PBS）中的白细胞（white
blood cells, WBCs）单细胞图像生成。

### 1.2 研究背景

高质量白细胞图像对血细胞形态学研究、分类模型训练和医学 AI
系统开发具有价值，但真实医学图像存在收集、标注和类别覆盖方面的限制。生成模型可以补充图像数据，但仅生成"看起来像白细胞"的图像还不够：生成图像还应符合指定的细胞形态属性，并尽可能保持合理的细胞结构和属性关系。

本项目将研究重点放在**形态属性条件生成（morphology-conditioned
generation）**，而不是仅仅提高通用图像质量指标或单纯扩充类别样本。

### 1.3 当前工作基础

-   已建立 NTU GPU Cluster 上的基础开发环境。
-   项目目录：`/projects/keyi005ssd/WBCDiffusion`
-   Conda 环境：`/projects/keyi005ssd/envs/wbcdiffusion`
-   Python：`3.11.16`
-   PyTorch：`2.8.0+cu128`
-   GPU 训练应通过 Slurm 调度到计算节点；Login
    节点仅用于编辑、准备和提交任务，不应直接执行正式 GPU 训练。
-   以上环境信息是已知配置；具体可用 GPU、CUDA
    runtime、数据路径、代码仓库状态和作业限制，每次运行前仍需在集群上检查。

------------------------------------------------------------------------

## 2. 研究目标：明确、可检验、无歧义

### 2.1 总体研究目标

**研究能否利用显式白细胞形态属性作为条件，生成形态属性符合指定目标、视觉质量合理且细胞结构具有生物学合理性的外周血涂片白细胞单细胞图像；并系统评估目标属性控制能力、非目标属性稳定性及属性组合的生物学一致性。**

英文表述：

> **To investigate whether explicit white blood cell morphological
> attributes can condition generative models to produce
> peripheral-blood-smear cell images that satisfy specified target
> attributes, while maintaining reasonable image quality, non-target
> attribute stability, and biologically plausible relationships among
> cellular structures.**

### 2.2 核心研究问题（Primary Research Question）

> **Can explicit morphological attribute conditioning improve
> controllable white blood cell image generation, and to what extent can
> the generated images satisfy target attributes while preserving
> non-target attributes and biologically plausible attribute
> relationships?**

中文解释：

显式输入白细胞形态属性后，模型是否比只输入细胞类别更能生成符合指定形态的图像？这种控制是否会错误地改变其他属性？多个属性组合起来时，结果是否仍然符合真实白细胞形态规律？

### 2.3 具体研究目标（Objectives）

**O1 --- 建立白细胞生成基线**

在选定的 WBC 数据集上训练或适配生成模型，获得可复现的 class-conditioned
baseline。首先确认模型能否生成具有合理细胞外观和数据集风格的图像。

**O2 --- 加入显式形态属性条件**

将数据集中可用的形态属性标签转换为结构化条件，比较仅使用细胞类别与使用"细胞类别 +
形态属性"两种条件方式。

**O3 --- 评价目标属性控制能力**

对目标属性进行条件指定，使用独立的属性识别器、人工检查或适用的定量分析，评估生成图像是否满足指定属性。

**O4 --- 评价非目标属性稳定性**

在只改变一个目标属性时，检查其他属性是否保持稳定。这里的"稳定"不是要求所有生物属性彼此独立；必须尊重真实数据中存在的生物学相关性。

**O5 --- 评价生物学一致性**

评估生成的单个属性及多属性组合是否符合真实数据中观察到的形态分布、结构关系和合理的属性共现规律。不得把训练集中的统计相关性直接等同于完整的医学因果规律。

**O6 --- 研究结构条件的潜在价值（后续阶段）**

在基础属性条件实验完成后，再判断是否需要引入细胞核、细胞质、空泡、颗粒等
segmentation masks
作为空间条件。该目标是后续候选方向，不是第一阶段必须实现的功能。

### 2.4 当前不属于本阶段目标的事项

-   不以单纯追求最低 FID 或宣称 SOTA 作为研究目标。
-   不把"能生成白细胞"直接等同于"实现了细粒度形态控制"。
-   不预设文本 Prompt、属性 embedding、segmentation conditioning
    中任何一种方法一定有效。
-   不在没有实验的情况下宣称属性独立性、生物学一致性或临床可用性。
-   不将合成图像混入主要真实测试集。
-   当前第一阶段不以诊断、临床决策或临床部署为目标。

------------------------------------------------------------------------

## 3. 形态属性与数据基础

### 3.1 WBCAtt+ 的角色

WBCAtt+
是当前优先考虑的数据资源，因为它面向白细胞图像，并提供比单纯细胞类别更细的形态学标注及细胞结构分割信息。

当前文献阅读中识别到的属性维度包括：

-   Cell size
-   Cell shape
-   Nucleus-to-cytoplasm ratio (N/C ratio)
-   Nucleus shape
-   Chromatin density
-   Cytoplasm texture
-   Cytoplasm color
-   Vacuoles
-   Granularity
-   Granule color
-   Granule type

**重要：** 上述列表来自目前阅读过的 WBCAtt+ 图示/论文信息。Codex
在处理真实数据前，必须以实际下载的数据说明、CSV schema、label mapping
和论文正式定义为准，不能自行猜测字段名称、类别编码、缺失值含义或属性类别顺序。

### 3.2 其他数据集

DinoBloom 曾被列入项目早期研究计划，但当前优先实验设想转向 WBCAtt+ 与
CytoDiff 风格方法的结合。DinoBloom
是否继续使用，需根据其数据许可、图像类型、标签、分割标注、样本数量和与研究问题的匹配程度再决定。

不得假设 WBCAtt+ 与 DinoBloom 的标签体系、图像风格或标注可以直接互换。

### 3.3 数据审计必须确认的内容

在训练前，必须完成以下审计并生成报告：

1.  数据来源、版本、下载日期、许可与引用要求。
2.  图像数量、文件格式、颜色通道、尺寸、位深、像素值范围。
3.  图像与标签文件的唯一匹配键；确认不存在错配。
4.  类别标签及每个属性的字段名、取值、编码、缺失值含义。
5.  每个类别和每个属性类别的样本分布。
6.  train/validation/test
    划分是否为官方划分；划分单位是否可能导致同一患者、同一视野或近重复图像泄漏。
7.  segmentation mask 的类别编码、颜色映射、尺寸、对齐关系及空 mask
    比例。
8.  重复图像、损坏文件、极端尺寸、异常像素值和异常标签。
9.  真实图像的染色、亮度、背景、细胞居中程度和图像质量差异。
10. 各属性组合在数据中的频率，标记极少见或数据中不存在的组合。

数据审计产物至少包括： - `data_audit.md` - `dataset_summary.json` -
`class_distribution.csv` - `attribute_distribution.csv` -
`attribute_cooccurrence.csv` - `split_integrity_report.md` -
必要的可视化样例图和 mask 检查图。

------------------------------------------------------------------------

## 4. 当前文献如何指导实验

本项目目前已重点速读以下工作。它们提供不同层面的参考，不应将它们描述成解决了完全相同的问题。

  ---------------------------------------------------------------------------------------------------------------------------------------------
  工作                    主要贡献/任务                                        对 WBCDiffusion 的作用
  ----------------------- ---------------------------------------------------- ----------------------------------------------------------------
  **WBCAtt+**             白细胞细粒度形态属性与细胞结构标注、属性识别和分割   数据/标签基础；属性定义；结构感知评价启发

  **CP2Image**            从 CellProfiler                                      属性控制实验设计；特征保留；单特征操控；连续插值启发
                          定量形态特征生成单细胞图像，并测试特征操控           

  **CytoDiff**            使用 Stable Diffusion 2.1、LoRA、类别和形态文本      白细胞生成直接对标；few-shot 领域适配；Prompt baseline；下游评价
                          Prompt 生成 WBC，用于数据增强和分类                  

  **MorphoDiff**          使用 latent diffusion，根据药物/基因 perturbation    条件编码、条件注入、latent diffusion、CellProfiler 特征评价启发
                          embedding 生成细胞形态响应                           

  **CytoDiffusion**       血细胞生成式分类、异常检测和鲁棒性分析               血细胞领域评价和生成式分析参考；不是形态属性条件生成的直接方法
  ---------------------------------------------------------------------------------------------------------------------------------------------

### 4.1 当前技术判断

-   CytoDiff
    使用形态学文本描述，但其主要目标是数据增强和下游分类；论文并未系统证明所有形态属性都能独立、精确控制。
-   CP2Image 的特征控制实验思路值得借鉴，但其数据和特征体系并不等同于
    WBCAtt+。
-   MorphoDiff 的条件编码思想可供后续参考，但其 perturbation 条件不是
    WBC 形态标签。
-   WBCAtt+
    的分割图可以为后续结构条件生成提供可能性，但第一阶段不应默认必须使用
    segmentation conditioning。
-   第五篇 CytoDiffusion
    的深入阅读可以与早期实验并行，不应成为启动数据审计和 baseline
    的阻塞条件。

------------------------------------------------------------------------

## 5. 第一阶段核心实验设计

### 5.1 总体策略

先建立可比较的生成基线，再逐步增加条件信息。第一阶段以**CytoDiff 风格的
Stable Diffusion 2.1 + LoRA
迁移/适配实验**作为候选起点，因为它与白细胞生成任务直接相关。

同时，项目原有的 DDPM → WBC-DDPM 路线仍保留为独立基线/研究路线。不要把
CytoDiff 迁移实验和原始 DDPM baseline
混为同一个实验，也不要在没有比较前认定哪一个更好。

**实验优先顺序：** 1. Dataset audit。 2. 复现或最小化适配 CytoDiff
风格的 class-conditioned baseline。 3. morphology-conditioned 版本。 4.
单属性操控和非目标属性稳定性评估。 5. 多属性组合与生物学一致性评估。 6.
根据失败模式决定结构条件或其他架构改进。 7. 并行推进原计划中的 DDPM
baseline，明确记录其与 CytoDiff-style baseline 的区别。

### 5.2 Experiment 0 --- Dataset Audit（必须先做）

**目的：** 确认数据可用、标签可信、训练划分正确。

**输入：** 官方 WBCAtt+ 数据文件及其说明。

**任务：** - 下载/定位数据并记录版本和许可。 -
解析图像、属性标签、类别标签、segmentation masks。 - 建立
image-to-label-to-mask 对应关系。 - 检查图像、mask、CSV
的数量是否一致。 - 检查 train/validation/test split。 -
统计类别与属性分布、缺失值和长尾属性。 - 生成样本网格和 mask
overlay，人工确认标签与图像对应。

**完成标准：** - 所有样本具有明确 ID 和 split。 -
标签字段含义和编码有数据文档支持。 - 无未解释的图像/标签错配。 -
输出审计报告和可复现脚本。 - 对有疑问的数据问题明确记录，不擅自修补。

### 5.3 Experiment A --- Class-conditioned Generation Baseline

**研究问题：** 只给定 WBC
类别时，模型能否生成符合目标数据集分布的单细胞图像？

**条件：** 细胞类别（cell class） בלבד。

**候选方法：** CytoDiff 风格的 Stable Diffusion 2.1 + LoRA
领域适配。先检查官方代码、模型许可、依赖和训练配置，再决定是否复用或重写。

**要求：** - 先跑通最小数据子集的 smoke test。 - 训练时仅使用 train
split。 - validation 用于模型选择，不用于梯度更新。 - test split
仅用于最终评估。 - 固定并记录随机种子、配置、checkpoint、代码
commit、数据版本。 - 保存真实图像与生成图像对照网格。

**评估：** -
FID/KID（需说明特征提取器、样本数和计算设置；单细胞数据应谨慎解释通用
Inception 指标）。 - 视觉质量与多样性。 -
细胞类别识别准确率（使用独立、未参与生成器训练的评价器；报告评价器局限）。 -
必要时专家盲评。 - 检查是否发生训练图像记忆/复制。

**完成标准：** - 训练和采样流程可复现。 -
能生成图像且无明显系统性数据处理错误。 - 完整保存配置、日志、checkpoint
和评估结果。 - 形成 class-conditioned baseline 报告。

### 5.4 Experiment B --- Morphology-conditioned Generation

**研究问题：**
在类别条件之外加入显式形态属性，是否提高生成图像对指定形态的符合程度？

**条件：** `cell class + selected morphological attributes`。

**第一版方法：** 将 WBCAtt+ 真实标签映射为规范化、可审计的文本
Prompt，先作为最简单的条件基线。字段到自然语言的映射必须由数据定义驱动，不得自行创造医学标签。

**示意 Prompt（仅为结构示例，不代表所有组合真实存在）：**

``` text
A peripheral blood smear image of a [CELL_CLASS],
with [NUCLEUS_SHAPE], [CHROMATIN_DENSITY],
[N_C_RATIO], [CYTOPLASM_TEXTURE], [GRANULARITY].
```

**注意：** - 只使用数据中真实存在且定义清楚的属性。 -
对缺失值使用明确策略：不输入、显式
unknown，或在实验中排除；不得将缺失值当作 negative。 -
对稀有属性类别报告样本数。 - 先选择少量可靠属性做
pilot，不要一次性塞入全部属性。 - 保留 Experiment A
的相同数据划分、采样数量和评估设置，保证公平比较。

**评估：** - Target Attribute Accuracy：目标属性是否被生成。 -
Attribute-wise precision/recall/F1 或适当的属性误差。 - 与 class-only
baseline 的对比。 - 视觉质量、多样性和失败案例分析。

**完成标准：** - Prompt 构造脚本可复现。 - 条件与样本 ID 一一对应。 -
结果能够与 Experiment A 公平比较。 - 明确哪些属性有效、无效或证据不足。

### 5.5 Experiment C --- Single-attribute Manipulation

**研究问题：**
固定类别和其余条件，只修改一个目标属性时，模型能否相应改变目标形态？

**实验方式：** - 选择数据中有足够样本支持的一种细胞类别。 -
选择一个具有明确类别定义、可识别且样本数足够的形态属性。 -
固定其他属性条件。 - 仅改变目标属性的取值，生成配对或可比较的样本。 -
尽可能使用相同初始噪声/随机种子进行配对采样，降低随机因素对比较的干扰。 -
对多个随机种子重复实验。

**评估：** - Target attribute change：目标属性是否按预期改变。 -
Non-target attribute stability：非目标属性是否发生非预期变化。 - Image
quality/diversity：控制是否以牺牲图像质量或多样性为代价。 - Biological
plausibility：属性改变后，相关属性组合是否仍合理。

**重要限制：** - 不要求所有非目标属性绝对不变。 -
若真实数据中目标属性与其他属性存在稳定关联，应分析并尊重该关联。 -
区分"非目标属性意外漂移"与"真实生物学相关变化"。

**完成标准：** - 至少一个属性完成有重复、有评价器支持的操控实验。 -
报告成功和失败案例。 - 不把单张成功样例当作控制能力的充分证据。

### 5.6 Experiment D --- Multi-attribute Combination and Biological Consistency

在 A--C 有初步结果后进行。

**研究问题：**
多个形态属性同时指定时，生成结果是否符合真实数据中观察到的合理属性组合？

**任务：** - 选择真实数据中有足够样本支持的常见属性组合。 -
另外选择少量边界/稀有组合作为压力测试，但不能将训练数据中不存在的组合直接称为生物学不合理。 -
比较生成组合的属性分布与真实数据分布。 - 检查结构关系，例如
nucleus、cytoplasm、vacuoles 和 granules 的空间位置。 - 结合
segmentation mask 或独立分割器检查结构。

**评估：** - Joint attribute accuracy。 - Attribute co-occurrence
distribution distance。 - Segmentation/region-level plausibility。 -
专家评价（若可获得）。 - 与真实数据的属性联合分布比较。

**完成标准：** - 明确报告模型能处理的属性组合范围。 -
对稀有组合给出不确定性和样本量说明。 -
不把数据集中没有出现的组合自动判为违反生物学规律。

### 5.7 Experiment E --- Segmentation-aware Conditioning（后续候选）

只有在 A--D 显示空间结构控制确实是主要瓶颈时再开展。

候选方向： - 将 WBCAtt+ segmentation mask 作为额外空间条件。 - 比较
class/attribute text-only 与 text + segmentation condition。 - 检查
nucleus、cytoplasm、vacuoles、granules 等结构是否位于合理区域。

这是后续研究选项，不是第一阶段预设的必做模型结构。

------------------------------------------------------------------------

## 6. CytoDiff 与 WBCAtt+ 的结合：当前判断与风险

### 6.1 为什么值得尝试

-   CytoDiff 已展示基于 Stable Diffusion 2.1、LoRA 和形态文本 Prompt 的
    WBC 生成方案。
-   WBCAtt+ 提供细粒度 WBC 形态标签和分割信息。
-   将两者结合，可以建立从类别条件到形态属性条件的递进实验。

### 6.2 为什么不是"直接拿数据训练"这么简单

两者的数据来源不同。CytoDiff 原论文使用 Munich AML Morphology
Dataset；WBCAtt+ 使用 PBC 数据。直接在 WBCAtt+
上训练属于新的数据适配实验，不是原论文严格复现。

训练前必须确认： - CytoDiff 官方代码依赖和许可证。 - Stable Diffusion
2.1 权重的使用许可。 - WBCAtt+ 数据许可与引用要求。 -
输入图像尺寸、颜色空间、归一化方式。 - LoRA 插入位置及训练参数。 -
Prompt 模板与标签映射。 - 数据 split 和测试集隔离。 -
类别和属性长尾问题。

### 6.3 结果解释

可能出现的情况： - Morphology Prompt 相比 class-only
有提升：支持显式形态条件有效的假设。 -
两者差异很小：文本条件可能没有被充分利用，或 baseline
已从类别中学到相关形态。 -
图像质量不错但属性准确率低：模型学会了总体外观，但没有可靠地遵循细粒度条件。 -
目标属性改变时其他属性漂移：存在条件耦合或模型控制能力不足，需要进一步分析。 -
只有常见属性有效：模型可能受长尾数据和类别共现分布限制。

以上都是待检验假设，不是预先确定的实验结论。

------------------------------------------------------------------------

## 7. 评价体系（Evaluation Protocol）

评价至少分为五个维度：

  -----------------------------------------------------------------------------------------------
  维度                    要回答的问题                       候选指标/方法
  ----------------------- ---------------------------------- ------------------------------------
  Image Quality           图像是否清晰、真实、符合数据域？   FID、KID、视觉检查、专家盲评

  Diversity               是否发生模式坍塌或重复生成？       LPIPS、特征多样性、重复/近重复检测

  Class Fidelity          生成图像是否符合指定 WBC 类别？    独立类别分类器、专家评价

  Attribute Control       指定形态属性是否实现？             独立属性识别器、attribute-wise
                                                             F1/accuracy/误差

  Biological Consistency  多属性和细胞结构是否合理？         属性共现统计、mask/region
                                                             检查、专家评价
  -----------------------------------------------------------------------------------------------

### 7.1 评价器独立性

-   属性识别器不能简单使用生成器内部训练目标作为评价。
-   尽可能使用独立训练、独立验证的识别器。
-   评价器训练数据和生成模型训练数据之间的关系必须记录。
-   报告评价器在真实 test split 上的性能。
-   识别器本身可能存在偏差，因此需要视觉或专家检查作为补充。

### 7.2 数据泄漏防护

-   真实 test images 不参与生成器训练、LoRA 微调或 Prompt 优化。
-   test images 不用于选择最佳 checkpoint。
-   如果同一患者/视野/原始图像产生多个
    crop，尽量按患者、视野或原图分组划分，避免跨 split 泄漏。
-   记录所有预处理和增强是否只在训练集拟合。
-   对生成图像做近重复检测，防止记忆训练图像被误认为高质量生成。

### 7.3 FID 的使用边界

FID/KID 可作为分布相似性指标，但不能单独证明： - 目标属性控制正确； -
非目标属性稳定； - 细胞结构正确； - 生物学合理； - 临床可用。

所有指标必须注明特征提取器、图像数量、分辨率、预处理和随机种子。

------------------------------------------------------------------------

## 8. 代码与实验工程要求（Codex 工作规范）

### 8.1 Codex 的角色

Codex
作为代码实现和工程辅助工具。它可以检查代码、编写脚本、整理配置、运行小规模测试、分析日志和实现模型模块；但研究假设、医学标签含义和实验结论必须由研究者确认。

### 8.2 开始改代码前

Codex 必须先： 1. 检查项目目录和现有文件。 2. 检查当前 Git
状态、分支和未提交改动。 3. 阅读 README、配置、训练入口和依赖。 4.
检查数据目录，不得假设数据已经下载。 5. 识别已有代码是否来自原始
DDPM、CytoDiff 或其他仓库。 6.
输出简短的代码库现状报告和拟修改文件清单。 7.
未经确认，不覆盖用户已有代码或 checkpoint。

### 8.3 推荐项目结构

``` text
WBCDiffusion/
├── README.md
├── PROJECT_PLAN.md
├── configs/
│   ├── data/
│   ├── cyto_class_conditioned/
│   ├── cyto_morphology_conditioned/
│   └── ddpm_baseline/
├── data/
│   ├── raw/                 # 原始数据；不提交到 Git
│   ├── processed/           # 预处理结果；不提交到 Git
│   └── splits/              # split 清单和版本信息
├── docs/
│   ├── data_audit.md
│   ├── experiment_log.md
│   ├── evaluation_protocol.md
│   └── decisions.md
├── scripts/
│   ├── audit_dataset.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── sample.py
│   └── evaluate.py
├── src/
│   ├── data/
│   ├── models/
│   ├── conditioning/
│   ├── training/
│   └── evaluation/
├── experiments/
│   ├── expA_class_conditioned/
│   ├── expB_morphology_conditioned/
│   └── expC_attribute_manipulation/
├── checkpoints/             # 不提交到 Git
├── logs/                    # 可按需归档
└── requirements.txt
```

该结构是建议方案。Codex
应先检查现有仓库，再增量调整；不要为了匹配此结构而大规模移动或删除现有文件。

### 8.4 可复现性要求

每次实验必须保存： - 唯一实验 ID。 - 运行时间和机器/GPU 信息。 - Git
commit hash 和 dirty status。 - 数据集版本、split 文件和数据路径。 -
完整配置文件。 - 随机种子。 - 模型结构、预训练权重来源。 -
optimizer、learning rate、batch size、训练步数/epoch。 -
图像预处理和增强配置。 - checkpoint 路径。 -
训练日志、采样结果和评价结果。 - 失败原因及人工决策。

配置应使用 YAML 或 JSON，不要把关键超参数散落在代码中。

### 8.5 Slurm 与 GPU 使用要求

-   不在 Login 节点执行正式 GPU 训练。
-   先通过短作业完成环境和数据 smoke test。
-   正式训练使用 Slurm `sbatch` 或获准的交互式 GPU 作业。
-   训练脚本应支持从 checkpoint 恢复。
-   保存 stdout/stderr 日志。
-   训练前检查 GPU 类型、显存、作业时限和队列策略。
-   不在脚本中硬编码特定 GPU 节点名称。

### 8.6 Codex 每项任务的交付格式

每次代码任务结束时，Codex 应说明： 1. 修改了哪些文件。 2.
每个文件的用途。 3. 执行了什么命令。 4. 测试是否通过及其证据。 5.
输出文件和 checkpoint 路径。 6. 已知问题和未完成事项。 7. 下一步建议。

Codex 不得虚构训练结果、指标、数据文件或命令执行成功状态。

------------------------------------------------------------------------

## 9. 近期执行计划与里程碑

### Phase 0 --- Repository and Dataset Audit

**当前第一优先级。**

-   [ ] 检查 WBCDiffusion 项目目录和 Git 状态。
-   [ ] 检查当前环境与 GPU 访问。
-   [ ] 确认 WBCAtt+ 官方数据下载方式、版本、许可和引用。
-   [ ] 下载或定位数据。
-   [ ] 解析图像、标签、mask 和 split。
-   [ ] 生成数据审计报告和可视化。
-   [ ] 确认可用于第一轮 pilot 的类别和属性。

**退出条件：** 数据对应关系、split、标签定义、基本图像质量均已确认。

### Phase 1 --- Class-conditioned Baseline

-   [ ] 检查 CytoDiff 官方代码和许可。
-   [ ] 建立独立、可复现的代码分支或实验目录。
-   [ ] 完成少量数据 smoke test。
-   [ ] 训练 class-conditioned baseline。
-   [ ] 生成固定样本数的验证图像。
-   [ ] 完成基本质量、多样性和类别保真评价。
-   [ ] 保存配置、checkpoint、日志和结果。

**退出条件：** 有可重复运行的 baseline 和书面实验报告。

### Phase 2 --- Morphology-conditioned Baseline

-   [ ] 从数据 schema 建立属性到 Prompt 的映射。
-   [ ] 选择样本数充足、定义明确的属性。
-   [ ] 训练或适配 morphology-conditioned 版本。
-   [ ] 与 Phase 1 使用公平的设置比较。
-   [ ] 用独立属性评价器检查条件符合度。

**退出条件：** 得到 class-only 与 class+attributes 的可比较结果。

### Phase 3 --- Attribute Manipulation

-   [ ] 选择一个属性开展单属性控制。
-   [ ] 固定类别和其他条件。
-   [ ] 控制初始噪声并使用多个随机种子。
-   [ ] 测量目标属性变化和非目标属性稳定性。
-   [ ] 分析真实数据中的属性相关性。
-   [ ] 整理成功/失败案例。

**退出条件：** 对至少一个属性的可控性有重复实验和量化证据。

### Phase 4 --- Biological Consistency and Further Models

-   [ ] 测试常见多属性组合。
-   [ ] 比较真实与生成属性共现分布。
-   [ ] 评估 segmentation/region-level plausibility。
-   [ ] 决定是否开展 segmentation-aware conditioning。
-   [ ] 根据证据决定是否迁移 MorphoDiff 条件注入思想。
-   [ ] 补充 CytoDiffusion 的评价方法阅读。

------------------------------------------------------------------------

## 10. 当前需要研究者确认的事项

以下信息不能由 Codex 自行猜测：

1.  WBCAtt+ 当前下载版本、实际本地路径和许可条款。
2.  数据文件是否已下载，以及具体 CSV、图像和 mask 文件名。
3.  官方 split
    是否适用于当前数据版本；如不适用，如何按患者/视野/原图分组。
4.  第一轮 pilot 选择哪种 WBC 类别及哪一个形态属性。
5.  CytoDiff 官方代码是否可直接运行、依赖是否兼容当前集群环境。
6.  是否将 CytoDiff-style Stable Diffusion 作为第一轮主
    baseline，还是先完成原计划 DDPM baseline。
7.  是否有导师/团队要求的具体数据使用、署名、许可或实验规范。

在这些问题确认前，Codex
可以进行只读检查、写数据审计脚本和准备配置，但不要擅自启动大规模训练或覆盖文件。

------------------------------------------------------------------------

## 11. 立即执行的第一条 Codex 指令

将本文件提供给 Codex 后，先让它执行**只读项目检查**，不要直接开始训练：

``` text
Read PROJECT_PLAN.md completely and treat it as the current project brief.

First perform a read-only audit of the existing repository:
1. Show the project tree (limited depth).
2. Report Git branch, commit, and uncommitted changes.
3. Identify existing training code, configs, datasets, checkpoints, and logs.
4. Check whether the configured Conda environment and PyTorch installation are available.
5. Do not modify, delete, move, or overwrite any files.
6. Do not start GPU training.
7. Report missing information and propose the smallest next implementation step.

Do not assume that WBCAtt+ or DinoBloom data has already been downloaded.
Do not invent dataset paths, label mappings, results, or completed experiments.
```

### 第一轮终端检查命令

在 NTU GPU Cluster 的 VS Code Terminal 中运行：

``` bash
cd /projects/keyi005ssd/WBCDiffusion

echo "===== PROJECT FILES ====="
find . -maxdepth 2 -type f | sort | head -100

echo "===== DIRECTORIES ====="
find . -maxdepth 3 -type d | sort | head -100

echo "===== GIT STATUS ====="
git status --short --branch
git log -1 --oneline

echo "===== PYTHON ENVIRONMENT ====="
conda activate /projects/keyi005ssd/envs/wbcdiffusion
python -c "import sys, torch; print('Python:', sys.version); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

------------------------------------------------------------------------

## 12. 项目成功标准

本项目不能只以"生成了几张好看的细胞图片"作为成功标准。

阶段性成功至少需要：

1.  **Reproducibility：** 数据、代码、配置和实验可复现。
2.  **Image Fidelity：** 生成图像具有合理的 WBC 外观和数据域特征。
3.  **Attribute Fidelity：** 生成图像符合指定形态属性。
4.  **Controllability：**
    改变目标条件能够产生可重复、可测量的目标属性变化。
5.  **Non-target Stability：** 非目标属性没有无法解释的漂移。
6.  **Biological Plausibility：**
    多属性和结构关系符合数据支持的生物学合理性。
7.  **Honest Evaluation：**
    使用独立测试数据、独立评价器，并明确指标局限。

**最终研究贡献应由实验结果决定。** 如果结果显示文本 Prompt
不足以实现精细控制，这本身也是有价值的发现，并可据此研究显式属性
embedding、结构条件或更适合的条件注入方法。

------------------------------------------------------------------------

## 13. 一句话项目摘要

**WBCDiffusion aims to develop and rigorously evaluate
morphology-conditioned generative models for peripheral-blood-smear
white blood cell images, progressing from class-conditioned generation
to explicit fine-grained attribute control, while assessing
target-attribute fidelity, non-target stability, and biological
plausibility.**

本文件是当前阶段的工作计划，后续应根据数据审计和真实实验结果持续更新版本，不应把计划中的任务写成已经完成的成果。
