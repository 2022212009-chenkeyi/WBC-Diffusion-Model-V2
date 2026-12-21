# Experiment A：类别条件生成 Eosinophil

**状态：训练、生成与计算评价已完成；血液学专家盲评未完成。**  
相关总记录：[A/B/C 流程复盘](experiment-retrospective-A-B-C.md)；原始时间线：[实验日志](../experiment_log.md)。

## 1. 研究问题与设计

问题是：只告诉生成模型目标类别为 Eosinophil，模型能否生成被独立识别为 Eosinophil 的血细胞图像？这一步建立类别生成基线，不测试细胞大小、空泡等细粒度形态控制。

采用 CytoDiff 的 Stable Diffusion 2.1 + LoRA 微调，不再延续旧 DDPM 方向。提示词固定为：

```text
peripheral blood smear image; cell_class=Eosinophil
```

## 2. 数据划分

使用已经下载的 WBCAtt+，没有重复下载。只选 Eosinophil：训练集 1,871 张，验证集 314 张，独立测试集 926 张。训练只读取 train，validation 用于 checkpoint 选择，test 在训练与生成条件固定后用于最终评价。整套冻结清单覆盖五个白细胞类别；A 只用其中的 Eosinophil 子集。

## 3. 模型训练流程

- 基础模型：`sd2-community/stable-diffusion-2-1-base`，revision `4e63672c03103b6c636b8fb4119ba982469b2955`。
- CytoDiff 源码固定 revision：`2e6c6715cd82003a399d5253f9aea1af8c2764be`。
- 对 U-Net 和文本编码器训练 LoRA，rank 16；图像 512×512；FP16；batch size 1；seed 2026。
- 优化器 AdamW，学习率 `1e-4`，cosine schedule，100 warmup steps；10 epochs，共 18,710 optimizer updates。
- 先做 smoke 检查训练、保存和采样链路，再提交正式训练。早期 smoke 暴露 tokenizer 路径不对，以及启用 gradient checkpointing 时文本编码器 LoRA 权重未更新的问题；修正路径并关闭 gradient checkpointing 后，smoke 验证 U-Net 与文本编码器的 LoRA 都确实有更新。
- 正式作业 `1783602` 成功完成。每轮用相同固定噪声/timestep 对 314 张验证图计算去噪损失，epoch 10 最低，为 0.118121，因此选 epoch 10 / step 18,710。该损失只用于选 checkpoint，不是图像医学质量分数。

## 4. 独立类别评价器

另行训练五类 ResNet18 分类器。它从随机权重开始，只用真实五类 train 训练，用 validation macro-F1（再看 accuracy）选模型；测试集仅最终打开一次。选中 epoch 23，真实 held-out test 准确率 99.58%，macro-F1 99.42%。在 926 张真实 Eosinophil test 图上，识别正确 925 张，recall 99.89%。这证明评价器在该划分上识别五类表现强，但不代表它能确认生成图的生物学合理性。

## 5. 生成和评价结果

使用选中的 LoRA 和固定类别提示词生成 926 张，随机种子 2026–2951。独立类别分类器将 926/926 张都判为 Eosinophil，平均 Eosinophil 概率约 0.999995。

与 926 张真实 Eosinophil test 比较，Inception-v3 pool3（2,048 维）特征下：FID 74.8407；KID 0.107585 ± 0.000307。它们表示特征分布仍有差异，不能单独解读为好/坏，也不是专门为血细胞验证的特征空间。

与 1,871 张训练图的重复检查：生成图内部没有 exact duplicate；最近训练图的 perceptual-hash 距离 8–22/64 bits，中位数 14，均值 14.16。抽查最近的两组没有发现整体直接复制，但哈希不能证明或排除记忆。少量图中可见游离紫色小结构、一个图像可能出现多个 WBC 样对象等瑕疵；未做完整盲法专家评审。

## 6. 遇到的问题及处理

1. 训练环境与 tokenizer 路径需对齐：第一次 smoke 在训练前退出，修正本地 tokenizer 路径后重跑。
2. gradient checkpointing 与当前 LoRA/text encoder 组合导致文本编码器 LoRA 梯度没有写入：关闭该选项后验证权重确有变化。
3. 独立分类器强不代表医学正确：报告中把分类器结果限定为类别特征匹配证据，并单独记录结构缺陷和专家评审缺口。
4. FID/KID 对显微图像解释有限：作为分布辅助值报告，不当作真实性结论。

## 7. 结论与边界

A 表明模型能够生成强烈符合 Eosinophil 分类器模式的图像。A 没有验证细粒度形态独立控制；也没有证明生成图像都真实、结构完整或符合临床标准。由于数据没有患者/玻片 ID，当前 split 不能称为患者独立划分。

## 8. 关键产物

- 训练脚本：`scripts/run_cytodiff_wbcattplus_formal.py`
- 生成脚本：`scripts/generate_expA_samples.py`
- 最终评价：`scripts/evaluate_expA_samples.py`
- 人工浏览页：`artifacts/expA/evaluation_samples/index.md`
- 训练 run：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-formal/1783602/`
- 最终评价 JSON：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-final-evaluation/1788708/expA_final_evaluation.json`
