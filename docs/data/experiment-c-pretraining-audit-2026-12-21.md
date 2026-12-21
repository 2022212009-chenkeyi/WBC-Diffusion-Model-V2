# Experiment C 训练前数据与代码审计

审计日期：2026-12-21 UTC  
状态：**只读审计已完成；未修改训练代码、原始数据或既有 checkpoint；未下载权重；未提交 GPU/Slurm 作业。等待研究者审阅。**

## 结论摘要

1. WBCAtt+ 原始清单有 **10,298** 张图像，仓库已冻结的去重后可用清单有 **10,284** 张：train 6,158、validation 1,028、test 3,098。它覆盖五个类别，不是仅 MO 子集。训练时应使用全体五类的 train rows（6,158 张），验证与测试保持独立；“完整数据集训练”不能解释为把 validation/test 加入训练。
2. 去重后 MO 的 `cytoplasm_vacuole` 标签为 **YES 653 / NO 766**；train 为 388/440，validation 为 62/84，test 为 203/242。原始字段只出现小写 `yes`/`no`，没有空白、`unknown` 或 `N/A` 值。
3. 其他四类也有显式 vacuole yes/no 标签，包括少量 yes。不能把它们当缺失或统一改成 no。用户的目标描述只适用于 MO；其他类的 vacuole 条件如何编码，需要在训练前明确。建议保留其原始标签，在非 MO 条件中只使用原类别与实际有效标签，不套用 “A monocyte …” 的句子；C1/C2 的非 MO prompt 必须完全相同。
4. per-image prompt 映射和变长文本本身有代码基础：CytoDiff 的 `DataDreamDataset` 可按文件名查 prompt，tokenizer 会对每条文本分别编码、padding 到 CLIP 固定长度。但**现有 A/B runner 不能直接执行 C**：它们硬编码 Eosinophil，且当前 `matek` 类别映射为 15 个细分类型，与 WBCAtt+ 五个类别不一致。
5. `field=value` 格式如果把 10 个非 vacuole 属性一起拼入文本，当前 SD 2.1 CLIP tokenizer 会产生 95 tokens；包括 vacuole 时最多 104 tokens。CLIP 最大长度为 77，当前训练代码会截断。C1/C2 给出的四条 MO 目标句分别为 13、13、30、28 tokens，本身不超限。必须在 prompt 方案定稿时解决全属性文本截断。
6. C1/C2 公平实现应是 **两次训练、四个生成条件**：C1 模型用 short 模板训练，并从同一 checkpoint 生成 YES/NO；C2 模型用 visual-definition 模板训练，并从同一 checkpoint 生成 YES/NO。四个生成组使用相同随机种子。各模型训练数据、初始化、预算、验证规则及非 MO prompt 完全一致，只有 MO Vacuoles 的描述形式变化。

## 1. 项目结构与已有流程

- 项目数据与属性清单位于 `data/splits/`；A/B 实验配置在 `configs/cyto_class_conditioned/`、`configs/cyto_morphology_conditioned/`。
- A runner：`scripts/run_cytodiff_wbcattplus_formal.py`。B runner：`scripts/run_cytodiff_wbcattplus_expB.py`。通用属性 prompt 构建器：`scripts/build_wbcattplus_prompts.py`。
- 已纳入并固定版本的 CytoDiff 训练源码在 `third_party/CytoDiff/training/`，来源 commit `2e6c6715cd82003a399d5253f9aea1af8c2764be`。
- A/B 使用 Stable Diffusion 2.1 snapshot `4e63672c03103b6c636b8fb4119ba982469b2955`；本地 cache 已存在。A checkpoint 在 `/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-formal/1783602/`；B checkpoint 在 `/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-formal/1791523/`。本审计未写入这些目录。
- 审计时未发现现有 `expC*` 输出目录或 C 相关排队作业。正式 C 应使用全新、分开的 C1/C2 run root，不能复用 A/B checkpoint 路径。

## 2. 数据来源、文件和图像对应关系

- 已下载数据目录：`/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/`；图像/掩膜目录为 `pbcseg_final_v1/`，官方标注 CSV 为 `annotations/pbc_attr_v1_ccrop_all.csv`。不需要重新下载。
- 当前目录中有 10,298 个 JPG 图像和 10,298 个配对 PNG mask。既有数据审计记录所有文件可解码、图像与 mask 尺寸匹配，原图为 RGB 360×360。
- 冻结属性清单 `data/splits/attribute_audit/wbcattplus_attribute_manifest.csv` 与 10,298 行源标注和 split 清单按 `img_name` 连接，并核验类别及 split 一致。源 CSV 的 `val` 已正规化为 `validation`。
- 去重报告记录 14 行完全相同的图像被排除；其中 train 11、validation 2、test 1。跨 split 的精确重复组已清除。以下统计均按 `qc_decision=keep` 的 10,284 行报告。
- 没有 patient/slide ID，因此官方图像 split 不能声称是患者级独立划分。

## 3. 完整数据集和类别分布

| 类别 | Train | Validation | Test | 去重后总数 |
|---|---:|---:|---:|---:|
| Basophil | 739 | 124 | 349 | 1,212 |
| Eosinophil | 1,871 | 314 | 926 | 3,111 |
| Lymphocyte | 736 | 111 | 367 | 1,214 |
| Monocyte | 828 | 146 | 445 | 1,419 |
| Neutrophil | 1,984 | 333 | 1,011 | 3,328 |
| **总计** | **6,158** | **1,028** | **3,098** | **10,284** |

五个类别在 train/validation/test 中都存在。当前 C 的完整训练数据应为五类全部 6,158 张 train 图；MO 是目标生成类别，不是生成器训练时唯一保留的类别。

## 4. Vacuoles 标签统计和适用性

官方字段名为 `cytoplasm_vacuole`，源 CSV 和冻结清单使用字面值 `yes` / `no`。完整原始清单 10,298 行的字段没有空白或其他值；去重排除 14 行后，可用数据仍只有 yes/no。

### MO 数量

| Split | MO 图像数 | YES | YES 比例 | NO | NO 比例 |
|---|---:|---:|---:|---:|---:|
| Train | 828 | 388 | 46.86% | 440 | 53.14% |
| Validation | 146 | 62 | 42.47% | 84 | 57.53% |
| Test | 445 | 203 | 45.62% | 242 | 54.38% |
| **总计** | **1,419** | **653** | **46.02%** | **766** | **53.98%** |

MO 的 train 两类样本量接近，没有明显的二比一标签失衡。C 的提示效应仍需测量，但不能预先把结果归因于严重的 YES/NO 数量不平衡。

### 其他类别的原始 Vacuoles 标签

| 类别 | Train YES/NO | Validation YES/NO | Test YES/NO | 全部 YES/NO |
|---|---:|---:|---:|---:|
| Basophil | 2 / 737 | 0 / 124 | 1 / 348 | 3 / 1,209 |
| Eosinophil | 5 / 1,866 | 2 / 312 | 3 / 923 | 10 / 3,101 |
| Lymphocyte | 0 / 736 | 0 / 111 | 0 / 367 | 0 / 1,214 |
| Neutrophil | 68 / 1,916 | 16 / 317 | 38 / 973 | 122 / 3,206 |

全体去重后数据合计 `cytoplasm_vacuole=yes` 788、`no` 9,496。非 MO 中存在明确 yes（Basophil 3、Eosinophil 10、Neutrophil 122），因此不能将非 MO 当成缺失，也不能强制改写为 no。当前数据没有 NA 码；如果 C 决定不在非 MO prompt 中使用该属性，应当是**省略条件**，不是改标签。

官方 WBCAtt+ 论文说明，细胞质中的 holes 被称为 cytoplasmic vacuoles，并报告 vacuoles 是 monocytes 和 neutrophils 的判别性特征之一。[WBCAtt+ 论文](https://www.sciencedirect.com/science/article/abs/pii/S1361841526002069) 用户所给 “clear, round, bubble-like” 是待测的扩展 prompt 描述，不应写成官方原始标签的逐字定义；建议在结果中称为 visual-definition wording，并在盲评中核对其语义是否与标注一致。

## 5. Train/validation/test 隔离

- 冻结清单：`data/splits/wbcattplus-split-manifest.csv`，SHA-256 `811ad1d2a92fb9c19b647ca7e8cd204228801a26de8c65299dd36b51fd5c14bc`。
- 官方源注释与 split/class 标签在属性清单构建中按文件名严格对齐；14 个完全重复图按既有 QC 决策排除。
- C1/C2 的训练 prompt 只能由 6,158 个 train rows 建立；1,028 个 validation rows 用于每轮 checkpoint 选择；3,098 个 test rows 只在模型、prompt 和生成协议固定后作一次最终评价。
- Vacuoles 评价器只用 MO train（828）训练、MO validation（146）选模型/阈值、MO test（445）最终评价。测试集标签不可用于 prompt 改写、阈值选择或 checkpoint 选择。

## 6. 当前训练器和完整五类加载限制

当前 A/B 使用 Stable Diffusion 2.1 VAE、U-Net、CLIP text encoder 和 LoRA；A/B run metadata 记录 LoRA rank 16，训练 U-Net 与 text encoder 的 LoRA，FP16，batch 1，AdamW，learning rate `1e-4`，cosine schedule、100 warmup steps，seed 2026、512 resolution、10 epochs。A/B 都没有启用 gradient checkpointing。图像由 CytoDiff loader 缩放到 512；360×360 方形图缩放后仍为方形，512 crop 不会丢掉额外边缘内容。

当前适配器在两个位置锁定 Eosinophil：

- A runner 要求 class-only Eosinophil prompt、1,871 train/314 validation，并传入 `target_class_idx=2`。
- B runner 要求 Eosinophil、`label;cell_size`、相同数量，并只 stage Eosinophil 子目录。
- 上游 `third_party/CytoDiff/training/util_data.py` 的 `SUBSET_NAMES["matek"]` 共有 15 个细分标签（如 Atypical/Typical Lymphocyte、多个 Neutrophil 亚型），而 WBCAtt+ 的 split manifest 只有五个大类名。`DataDreamDataset` 未设 target class 时会按 `SUBSET_NAMES` 查找每个类别目录，因此直接取消 Eosinophil 限制会尝试加载不存在的目录；也不能直接把 WBCAtt+ 五类按位置传给现有 15 类 mapping。

**结论：现有 SD2.1+LoRA 主体可以保留，但现有 runner 不能直接支持完整 WBCAtt+。** 应新增独立 C runner，在运行时/本地适配器中给 loader 明确设置五个 WBCAtt+ 类别，并校验所有类别行数、prompt map 覆盖率、重复 ID、split 交集和每类 staged 文件数。不要改写 A/B runner 或 `third_party` 既有文件来凑 C。

## 7. Prompt 构建和 C1/C2 可行性

- 现有 `scripts/build_wbcattplus_prompts.py` 能按字段构造 `cell_class=...; field=value`，保留原值，并有 `error/unknown/omit` 缺失策略；但 `class-filter` 是对全体 prompt 统一筛选，不支持“全五类训练，只有 MO 使用特定 vacuole 句子”的 C 条件逻辑。
- 已有 B 本地扩展允许 `WBCCYTO_PROMPT_BY_IMAGE` 指向按文件 basename 映射 prompt 的 JSON。`DataDreamDataset` 对每张图片读取独立 prompt；`tokenize_prompt` 使用 CLIP tokenizer 固定 padding 并启用 truncation。因此不同图片可以使用不同内容和长度，但必须严格核验映射完整且 prompt 没有被截断。
- SD 2.1 tokenizer 最大长度为 77 tokens。只测用户给出的四句：short YES 13、short NO 13、visual YES 30、visual NO 28 tokens，均安全。
- 按当前 prompt builder 的 `peripheral blood smear image; cell_class=...; field=value` 拼接形式，如果加入全部 11 个属性，全部 10,284 行都超过 77 tokens，最大 104；即使不加 `cytoplasm_vacuole`，把其余 10 个属性全部拼入，也全部超过 77，最大 95。当前 trainer 会截断超长 prompt。这会让一部分属性监督静默丢失，破坏“使用所有有效属性信息”和 C1/C2 公平比较。
- **C1/C2 应是两次训练，而非四个独立模型。** C1 模型训练时，所有 MO train/validation 样本用 short YES/NO 模板；C2 模型用 visual-definition YES/NO 模板。同一个模型分别按 YES/NO prompt 生成。四个条件使用同样 seeds，训练设置、数据、non-MO prompts、验证规则完全相同。
- 仍需在训练前定稿 non-MO prompt：官方 CSV 对非 MO 也提供真实 yes/no，方案要求使用其有效属性但禁止套用 MO-specific 句子。建议非 MO 的类别和其有效属性用同一个短、无歧义的通用编码，C1/C2 完全共享；MO 使用指定句式。必须对每条最终字符串做实际 tokenizer 长度检查，并规定截断为零。不要把缺失/NA（当前可用清单里没有）写成 NO。
- 还需定稿 MO 是否只加入类别+Vacuoles，还是同时加入其他 MO 属性。若加入，C1 与 C2 除 vacuole wording 外的属性值、顺序、分隔符必须逐字相同；生成四组时也要固定相同的非目标条件，否则不能把输出差异归因于 vacuole wording。

## 8. C1/C2 推荐的实施配置（未执行）

| 项目 | C1 | C2 |
|---|---|---|
| 数据 | 同一冻结清单，全部 6,158 train rows / 1,028 validation rows，五类都进入 | 完全相同 |
| 初始化 | 同一 SD 2.1 snapshot、全新 LoRA 初始化，seed 2026 | 同一初始化快照和 seed |
| MO YES/NO wording | 用户给定的 short prompts | 用户给定的 visual-definition prompts |
| Non-MO prompt | 同一份确定性 prompt manifest；只保留该图类别和按协议选定的有效非目标属性 | 与 C1 完全相同 |
| 训练设置 | 512、LoRA rank 16、U-Net/text encoder LoRA、batch 1、AdamW 1e-4、FP16、cosine+100 warmup、10 epochs | 完全相同 |
| 训练量 | 6,158×10 = 61,580 optimizer updates | 61,580 updates |
| Checkpoint 选择 | 1,028 张 validation 的 per-image prompt 固定噪声去噪 loss 最低 | 相同规则 |
| 生成 | 同 checkpoint 的 MO YES/NO 两条件，同一 seed 列表 | 同一 seed 列表 |

建议先把样本数定为每个生成条件 926，保持与 A/B 相同量级；四组共 3,704 张。若决定 500–1,000，四个组必须使用同一数量和完全相同的 seed 列表。

## 9. 评价器与评价设计

- **类别一致性：**已有五类 ResNet18 独立分类器；真实全类 test accuracy 99.58%，Monocyte test F1 约 98.99%。可用于生成图 Monocyte 预测比例/概率分布，但不能单独证明医学有效性。
- **Vacuoles：**项目现有 evaluator 只有五类分类器和 Eosinophil cell-size 二分类器，没有 MO Vacuoles evaluator。需另建或引入独立二分类器：MO train 828（YES 388/NO 440）训练、validation 146（62/84）选模型、test 445（203/242）只最终报告 accuracy/precision/recall/macro-F1/confusion matrix。用它计算 C1、C2 的 `ΔP=P(YES|prompt YES)-P(YES|prompt NO)`，同时报告 evaluator 在真实 test 的指标。分类器分数不能代替病理专家判断。
- **非目标稳定性：**现有代码没有可用于生成图的全属性评估器。C 的主张包含保留非目标属性，因此至少要选定可可靠验证的属性并训练/校准独立评估器；也要基于相同 seed 比较四组非目标输出。不要只报告 vacuole classifier。
- **生物学合理性：**官方 mask 有语义标签：0 Others、1 Cytoplasm、2 Nucleus、3 Platelets、4 RBC、5 Vacuoles。可用于真实图分析及训练独立分割器，但 mask 是语义图而非实例标注；不能默认可以直接测量生成图。重点人工检查空泡是否在 cytoplasm 内、异常大洞、核结构和 MO 整体形态，并记录盲评流程。
- **FID/KID 样本量问题：**MO test 只有 445 张。A/B 评价设置 KID `subset_size=900`，不能照抄到 C；若用 MO test 做 real reference，KID subset 必须小于等于 445（建议预先定为 400）。FID feature=2048 在 445 张 real image 上也会有较大抽样不确定性，因此作为次要指标、与 C1/C2 用相同设置，并说明局限。不能为了凑 KID 900 把 test 和 validation 混在一起。
- 另外报告固定随机配对图、低置信度图、训练集近邻检查。最终生成协议锁定后才打开 test。

## 10. 需要新增/调整的文件（本阶段未修改）

1. 新增 C 专属配置，例如 `configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml`：记录 C1/C2 wording、完整数据 split hashes、数据条件规则及独立输出目录。
2. 新增 C prompt manifest builder：全五类、每图 prompt 映射、MO 专属 C1/C2 规则、非 MO 显式标签处理、CLIP token 上限硬检查、逐类/逐 split 计数和 checksum。
3. 新增 C runner/loader adapter：配置五类 WBCAtt+ class map，stage 全部五类 train/validation，per-image prompts；不要复用 B 的 Eosinophil-only `EXPECTED_CLASS`、`CLASS_INDEX=2` 或 1,871/314 断言。
4. 新增两个独立 formal Slurm wrapper：分别跑 C1、C2，使用独立输出路径和元数据，不能覆写 A/B；在报告批准之后才可以提交。
5. 新增 C sampling 和 evaluation scripts：加载各自 adapter，四个条件共享 seeds；训练/验证使用 C1/C2 对应 prompt，推理也使用一致 wording。
6. 新增 MO Vacuoles evaluator 和必要的非目标属性 evaluator/盲评表。现有 Eosinophil cell-size evaluator不能用于 C。

## 11. 资源估计与风险

- A/B 在 A6000 上约 1 小时 27–30 分钟，各完成 18,710 updates。C 每个模型 61,580 updates，按相近吞吐量线性外推约 **4.8–5 小时/模型**；C1+C2 顺序训练约 **10 小时**，加队列、保存/加载和波动后建议留 12–24 小时。此为估算，实际依共享集群负载变化。
- A/B 两种 prompt 共 1,852 张生成用约 31.5 分钟。C 四组各 926 张共 3,704 张，线性估算约 63 分钟，另加两次模型载入与评价开销。可使用现有 A6000/22G/4 CPU 作业规格，具体资源需在批准后核查队列策略。
- 主要风险：15 类到 5 类的 loader mapping 不匹配；长 prompt 被截断；MO/non-MO vacuole supervision 规则不明；C2 wording 可能超出数据集 label 的原始定义；MO 验证集只有 146 张，vacuole YES 只有 62 张；没有可靠的生成图分割评估器；完整数据包含类别与属性共现，模型可能靠类别先验推断 vacuole；无患者 ID；非目标属性没有现成生成图评价器；FID/KID 对 445 张 MO test 的估计不稳定。

## 审计中核对的代码与记录

- `data/splits/attribute_audit/dataset_summary.json`
- `data/splits/attribute_audit/wbcattplus_attribute_manifest.csv`
- `data/splits/wbcattplus-dedup-report.json`
- `scripts/build_wbcattplus_attribute_manifest.py`
- `scripts/build_wbcattplus_prompts.py`
- `scripts/run_cytodiff_wbcattplus_formal.py`
- `scripts/run_cytodiff_wbcattplus_expB.py`
- `third_party/CytoDiff/training/main.py`, `config.py`, `util_data.py`
- `docs/evaluation_protocol.md`
- `docs/data/experiment-b-pretraining-audit-2026-12-15.md`

## 外部定义参考

- [WBCAtt+ 官方论文](https://www.sciencedirect.com/science/article/abs/pii/S1361841526002069)：属性与像素级语义标注。
- [WBCAtt 原始论文](https://papers.nips.cc/paper/2023/file/9f34484e5b8d87f09cc58c292a1c9f5d-Paper-Datasets_and_Benchmarks.pdf)：属性定义与标注背景。
- [WBCAtt+ 官方代码/数据说明](https://github.com/apple2373/wbcattplus)：文件与模型说明。
