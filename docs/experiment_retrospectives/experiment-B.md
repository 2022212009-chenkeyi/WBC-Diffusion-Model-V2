# Experiment B：Eosinophil 的 cell_size 条件控制

**状态：正式训练、成对生成与计算评价已完成；专家盲评未完成。**  
相关总记录：[A/B/C 流程复盘](experiment-retrospective-A-B-C.md)；原始时间线：[实验日志](../experiment_log.md)；训练前审计：[B 审计方案](../data/experiment-b-pretraining-audit-2026-12-15.md)。

## 1. 研究问题与设计

B 在 A 的类别条件上增加 `cell_size=big/small`，问模型能否在保持 Eosinophil 类别的同时按提示改变细胞大小。数据定义中的 big 是白细胞直径大于邻近红细胞直径的两倍，属于相对大小概念。

设计为**一个混合 big/small 条件的模型**，再从同一个 checkpoint 分别按 big 和 small 生成。若训练两个只含单一大小的模型，会同时改变训练图数量和训练条件，比较不公平。

Prompt 示例：

```text
peripheral blood smear image; cell_class=Eosinophil; cell_size=big
peripheral blood smear image; cell_class=Eosinophil; cell_size=small
```

## 2. 数据与训练流程

- train：1,871 张 Eosinophil，big 1,188、small 683。
- validation：314 张；test：926 张，仅最终评价使用。
- 训练继续使用 SD2.1 固定 snapshot 与 CytoDiff 固定源码；512×512、seed 2026、LoRA rank 16、训练 U-Net 和文本编码器、batch 1、FP16、AdamW `1e-4`、cosine + 100 warmup、10 epochs / 18,710 updates。
- B 的关键适配是每个图像有各自的 prompt。原版 loader 对一个类别默认只发同一个 prompt，不能直接分辨 big/small；因此增加 image filename → prompt 的映射，并在 validation checkpoint scoring 时也按每张验证图匹配其 prompt。
- 正式训练 job `1791523` 完成，epoch 10 / step 18,710 被选中，固定噪声验证去噪损失 0.1181056；test 未用于训练或选择。

## 3. 属性评价器准备

另训真实图 Eosinophil `cell_size` 二分类 ResNet18，只用 train 训练、validation 选择，再用 test 检查。验证选择的模型在真实 test 上 accuracy 77.65%、macro-F1 76.59%；big F1 81.57%、small F1 71.60%。因此它可以提供独立信号，但不是无误差的“真值裁判”。

训练前也检查过语义 mask 面积代理：在 314 张 Eosinophil validation 上 accuracy 60.19%、macro-F1 59.36%，big recall 37.50%。RBC 区域会合并或断裂，且生成图没有真值 mask，所以这个代理不用于主结论。还抽查了 20 张 train/validation crop，样本中邻近 RBC 可见；这是抽样检查，不代表所有图都保留同样上下文。

## 4. 生成协议和结果

用同一个 B checkpoint 分别按 big、small 生成各 926 张，共用 seed 2026–2951，因此每个 seed 有一张 big 和一张 small 可配对比较；采样 25 steps、guidance 7.5。

- 五类分类器把 big 与 small 两组均判成 Eosinophil：各 926/926。
- 大小评价器在 big prompt 图片中判 big 的比例：**97.95%**。
- 在 small prompt 图片中判 small 的比例：**17.17%**。
- 配对预测 big 概率平均变化：0.163；预测大小类别切换的配对比例：15.33%。三组随机配对图和少量低置信度图的非正式视觉检查也没看到明显一致的相对大小变化。
- 为整体分布对比，按预先固定的 validation 比例组成 926 张混合图（566 big + 360 small）。与 926 张真实 Eosinophil test 比较，FID 77.30，KID 0.11184 ± 0.00029；A 对照为 74.84 / 0.1076 ± 0.0003。两组不是 microscopy-specific 质量分数。

## 5. 遇到的问题及处理

1. **loader 默认每类一个 prompt。** 如果照用，big/small 标签会被抹掉。新增逐图 prompt 映射，并让训练与验证都使用该映射；先用小 smoke 验证 prompt 绑定及验证数据没有读 test，再跑正式实验。
2. **small 样本少于 big。** 保留同一 mixed model 和真实分布，不复制样本或拆成两个模型；在结果里报告不平衡及 small 控制较弱。
3. **评价器准确率有限。** 把生成图预测解释为评价器判断，报告其真实 test 表现，不写成专家确认的真实大小。
4. **mask area proxy 不够可靠。** 只记录为探索性审计，不作为主要的生成属性结论。

## 6. 结论与边界

B 的类别控制结果继续较强，但属性结果明显不对称：big prompt 很容易得到“被评估器判为 big”的图，small prompt 却很难诱发 small 判定。因评价器有约 22% 的真实 test 错误，不能把 97.95%/17.17%当作无误差的生物学真值。实验支持“当前模型的 cell_size 独立控制能力不足，尤其 small 条件弱”，但不能断言模型完全没有任何尺寸相关学习。

## 7. 关键产物

- 训练脚本：`scripts/run_cytodiff_wbcattplus_expB.py`
- 生成脚本：`scripts/generate_expB_samples.py`
- 评价脚本：`scripts/evaluate_expB_samples.py`
- 属性评价器：`scripts/train_expB_cell_size_evaluator.py`
- same-seed 对比图：`artifacts/expB/paired_comparison/page-01.png` 至 `page-03.png`
- 图库：`artifacts/expB/index.md`
- 最终结果：`/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-final-evaluation/1791523/expB_final_evaluation.json`



我的记录：
1、由于big和small的训练样本不平衡，big的样本数量远大于small，所以猜测模型没能更好的学会small的形态。
2、所以在实验C中，更换为研究cytoplasm_vacuoles = yes/no in monocytes (MO)，这个attribute类别更加均衡，更可以看出模型能否学会形态并生成指定的形态结构。
3、为了让训练出来的模型更具有可扩展性，可以适应更多种类的WBC而不是训练单一种类、生成单一种类，在实验C中直接输入WBCAtt+的全类别数据集，而不是单一EO/MO subset。
4、C1和C2对比可以探讨加入文本特征描述而不是单纯的属性标签，是否会让生成结果更逼真？
5、文本encoder和编码encoder都是输入方式，如果输入的信息足够丰富，那么输入方式可能不会有太大差别，但是还需要设计实验进行验证？