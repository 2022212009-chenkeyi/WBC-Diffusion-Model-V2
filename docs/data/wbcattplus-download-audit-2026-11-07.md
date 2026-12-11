# WBCAtt+ 下载与初步核对

检查日期：2026-11-07

## 来源与存储

- Hugging Face：[apple2373/wbcattplus](https://huggingface.co/datasets/apple2373/wbcattplus)
- 作者仓库：[apple2373/wbcattplus](https://github.com/apple2373/wbcattplus)
- Hugging Face 页面标注许可为 MIT；论文引用信息见数据集页面和作者仓库。
- HDD 目录：`/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/`
- 压缩包：`pbcseg_final_v1.tar`，190,085,120 bytes；SHA-256：`2a1730ce3a772e34bd1089b1aec44597e75b94ab0d26fbe697cb1189a9155090`
- 解压目录：`pbcseg_final_v1/`；作者划分/属性 CSV 在 `annotations/`。

## 初步清点

压缩包包含 10,298 张 JPG 裁剪细胞图及 10,298 张对应的 PNG 分割掩膜。作者合并标注表共 10,298 行，图像名均能与归档中的图像和掩膜文件一一匹配。归档结构检查未发现绝对路径、`..` 路径穿越或链接条目。

| 作者划分 | 图像数 | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil |
|---|---:|---:|---:|---:|---:|---:|
| Train | 6,169 | 744 | 1,876 | 736 | 829 | 1,984 |
| Validation | 1,030 | 125 | 314 | 111 | 146 | 334 |
| Test | 3,099 | 349 | 927 | 367 | 445 | 1,011 |
| Total | 10,298 | 1,218 | 3,117 | 1,214 | 1,420 | 3,329 |

合并 CSV 含五类标签和 11 个形态属性字段，初步检查这些字段没有空值。无条件训练只使用 JPG 图像；类别和属性只用于数据拆分核对及生成后的统计，PNG 掩膜不作为模型输入。

## 后续全量核查

以上检查已于 2026-11-08 完成。详情、最终清单及去重决定见 [`wbcattplus-data-audit-2026-11-08.md`](wbcattplus-data-audit-2026-11-08.md)。全量扫描核实了 10,298 张图像/掩膜可读；修正作者 CSV 中 `val` 的命名差异后，按精确像素重复排除得到 train/validation/test = 6,158/1,028/3,098，并冻结了清单。训练尚待短流程预检。
