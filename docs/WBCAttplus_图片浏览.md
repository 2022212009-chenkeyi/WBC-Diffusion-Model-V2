# WBCAtt+ 图片浏览

在 VS Code 文件列表中打开本文件，即可按 `Ctrl+Shift+V`（macOS：`Cmd+Shift+V`）打开预览。下面展示仓库里已有的 WBCAtt+ 图片与分割标注总览图，不会复制或重新下载原始数据。

> 每张总览图把多张图片及其对应标注排在一起，适合快速浏览。它不是数据集中的单张原图。

## 嗜酸性粒细胞（Eosinophil）

![WBCAtt+ 嗜酸性粒细胞图片与标注总览](figures/wbcattplus_audit/eosinophil_image_mask_contact_sheet.jpg)

## 嗜碱性粒细胞（Basophil）

![WBCAtt+ 嗜碱性粒细胞图片与标注总览](figures/wbcattplus_audit/basophil_image_mask_contact_sheet.jpg)

## 淋巴细胞（Lymphocyte）

![WBCAtt+ 淋巴细胞图片与标注总览](figures/wbcattplus_audit/lymphocyte_image_mask_contact_sheet.jpg)

## 单核细胞（Monocyte）

![WBCAtt+ 单核细胞图片与标注总览](figures/wbcattplus_audit/monocyte_image_mask_contact_sheet.jpg)

## 中性粒细胞（Neutrophil）

![WBCAtt+ 中性粒细胞图片与标注总览](figures/wbcattplus_audit/neutrophil_image_mask_contact_sheet.jpg)

## 查看单张原图

原图已经下载在共享数据盘。仓库中的 [`data/WBCAttplus_originals/`](../data/WBCAttplus_originals/) 是指向原始图片目录的快捷入口；它不会复制图片，也已设为 Git 忽略。

在 VS Code 左侧文件列表中展开 `data` → `WBCAttplus_originals`，搜索或打开单张 `.jpg` 即可查看；对应的分割标注是同名 `_mask.png` 文件。也可以在终端直接打开目录：

```text
data/WBCAttplus_originals/
```

这个入口要求 VS Code 当前连接的环境能访问 `/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1/`。已在当前环境验证此入口可读。
