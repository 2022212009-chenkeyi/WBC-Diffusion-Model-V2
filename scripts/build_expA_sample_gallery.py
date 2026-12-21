#!/usr/bin/env python3
"""Create paginated VS Code Markdown galleries for a generated image run."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--gallery-dir", type=Path, default=Path("artifacts/expA/evaluation_samples"))
    parser.add_argument("--assets-dir", type=Path, default=Path("artifacts/expA/generated-assets/evaluation_samples"))
    parser.add_argument("--page-size", type=int, default=50)
    args = parser.parse_args()

    sample_dir = args.sample_dir.resolve(strict=True)
    gallery_dir = args.gallery_dir.resolve()
    assets_dir = args.assets_dir.resolve()
    images = sorted(sample_dir.glob("sample-*.png"))
    if not images:
        raise ValueError(f"No generated sample PNGs in {sample_dir}")
    if args.page_size < 1:
        raise ValueError("page-size must be positive")
    assets_dir.parent.mkdir(parents=True, exist_ok=True)
    if assets_dir.is_symlink():
        if assets_dir.resolve() != sample_dir:
            assets_dir.unlink()
            assets_dir.symlink_to(sample_dir, target_is_directory=True)
    elif assets_dir.exists():
        raise FileExistsError(f"Refusing to replace non-symlink path: {assets_dir}")
    else:
        assets_dir.symlink_to(sample_dir, target_is_directory=True)

    gallery_dir.mkdir(parents=True, exist_ok=True)
    page_count = (len(images) + args.page_size - 1) // args.page_size
    index_lines = [
        "# Experiment A 生成图（Eosinophil）",
        "",
        f"共 {len(images)} 张，由固定提示词和随机种子生成。图片仍在共享数据盘，此页通过快捷链接查看，不复制图片。",
        "",
        "在 VS Code 中打开页面后按 `Ctrl+Shift+V` 预览。每页最多显示 " + str(args.page_size) + " 张，以免一次加载过多图片。",
        "",
    ]
    for page in range(page_count):
        name = f"page-{page + 1:02d}.md"
        start = page * args.page_size + 1
        end = min((page + 1) * args.page_size, len(images))
        index_lines.append(f"- [第 {page + 1} 页：图片 {start}–{end}]({name})")
        selected = images[page * args.page_size : (page + 1) * args.page_size]
        lines = [f"# Experiment A 生成图：第 {page + 1} 页", "", "[返回图片目录](index.md)", ""]
        for image in selected:
            rel = Path("../generated-assets/evaluation_samples") / image.name
            lines.extend([f"## {image.stem}", "", f"![{image.name}]({rel.as_posix()})", ""])
        (gallery_dir / name).write_text("\n".join(lines), encoding="utf-8")
    (gallery_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Indexed {len(images)} images in {page_count} pages: {gallery_dir / 'index.md'}")
    print(f"Image shortcut: {assets_dir} -> {sample_dir}")


if __name__ == "__main__":
    main()
