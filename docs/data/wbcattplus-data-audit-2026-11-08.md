# WBCAtt+ 数据核查与训练清单

核查日期：2026-11-08
来源：[Hugging Face `apple2373/wbcattplus`](https://huggingface.co/datasets/apple2373/wbcattplus)
HDD 根目录：`/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1/`

## 核查结论

- 全量 10,298 张 JPG 和 10,298 张配对 PNG 掩膜均可解码，尺寸均为 360×360；所有 JPG 均为 RGB。图像与对应掩膜尺寸一致。
- 60 张分层抽样图像（每类 12 张）中，白细胞主体总体清楚；个别视野含相邻细胞或边缘截断，未见明显空白、损坏或严重模糊的样本。
- 掩膜是灰度分割图，值域为 0–4。预览时已拉伸灰度方便查看；掩膜只用于核查，**不会作为无条件 DDPM 输入**。
- 作者 CSV 将验证集写作 `val`，正式清单已统一成 `validation`。
- 检出 14 组完全相同的解码后 RGB 图像，其中 6 组跨 train/validation/test 划分。为避免重复样本影响训练或造成测试泄漏，清单对每组确定性保留一张：跨划分时优先保留 test，其余精确副本标记为排除；同一划分内保留文件名排序靠前的一张。
- 与 Raabin 所有保留拆分做 256×256 LANCZOS 后的精确像素重复检查，未发现匹配。

## 最终可用拆分

| 拆分 | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | 总数 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 739 | 1,871 | 736 | 828 | 1,984 | 6,158 |
| Validation | 124 | 314 | 111 | 146 | 333 | 1,028 |
| Test | 349 | 926 | 367 | 445 | 1,011 | 3,098 |
| Total | 1,212 | 3,111 | 1,214 | 1,419 | 3,328 | 10,284 |

重复排除数量为 train 11、validation 2、test 1。测试集类别构成基本保持作者原划分，唯一减少的一张是测试集内部完全重复图像。患者/玻片 ID 未提供，因此不能声称这是患者级独立拆分。

## 固定产物

- 冻结清单：[`wbcattplus-split-manifest.csv`](../../data/splits/wbcattplus-split-manifest.csv)
- 清单 SHA-256：`811ad1d2a92fb9c19b647ca7e8cd204228801a26de8c65299dd36b51fd5c14bc`
- 重复排除逐项记录：[`wbcattplus-duplicate-decisions.csv`](../../data/splits/wbcattplus-duplicate-decisions.csv)
- 计数与去重机器报告：[`wbcattplus-dedup-report.json`](wbcattplus-dedup-report.json)
- 五类配对图像/掩膜抽样联系表：[`wbcattplus_audit/`](../figures/wbcattplus_audit/)

完整图像审计作业 277651 已读完所有源 JPG/掩膜及 Raabin 比对清单。作业最后以非零退出，是因为初版审计程序未识别作者 CSV 的 `val` 简写；1030 条错误全部属于这一种划分名称问题。图像解码、掩膜配对均无错误。修正后，正式清单通过拆分计数和跨拆分精确重复检查。

## 训练使用规则

无条件模型只读取冻结清单里 `split=train` 且 `qc_decision=keep` 的 JPG。验证集只用于固定种子的噪声预测损失监控；test 只用于训练完成后的最终评估。类别标签和掩膜不输入模型。输入处理与 Raabin 基线一致：RGB、整图 LANCZOS 缩放到 256×256、像素归一化到 [-1,1]，不做颜色增强、随机裁剪或翻转。
