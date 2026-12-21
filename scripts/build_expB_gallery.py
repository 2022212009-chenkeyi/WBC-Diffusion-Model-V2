#!/usr/bin/env python3
"""Create paginated VS Code galleries for both Experiment B prompts."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--gallery-root", type=Path, default=Path("artifacts/expB"))
    parser.add_argument("--page-size", type=int, default=50)
    args = parser.parse_args()
    sample_root = args.sample_root.resolve(strict=True)
    gallery_root = args.gallery_root.resolve()
    if args.page_size < 1:
        raise ValueError("page-size must be positive")
    asset_root = gallery_root / "generated-assets"
    asset_root.mkdir(parents=True, exist_ok=True)
    gallery_root.mkdir(parents=True, exist_ok=True)

    index = ["# Experiment B 生成图", "", "同一随机种子分别生成 big 和 small 条件的图像。图片存放在共享数据盘，通过快捷链接查看。",
             "", "在 VS Code 中打开分页后按 `Ctrl+Shift+V` 预览。每页最多 50 张。", ""]
    for condition in ("big", "small"):
        sample_dir = sample_root / condition
        images = sorted(sample_dir.glob("sample-*.png"))
        if len(images) != 926:
            raise ValueError(f"Expected 926 {condition} images, found {len(images)}")
        shortcut = asset_root / condition
        if shortcut.is_symlink():
            if shortcut.resolve() != sample_dir.resolve():
                shortcut.unlink()
                shortcut.symlink_to(sample_dir, target_is_directory=True)
        elif shortcut.exists():
            raise FileExistsError(f"Refusing to replace non-symlink: {shortcut}")
        else:
            shortcut.symlink_to(sample_dir, target_is_directory=True)

        condition_root = gallery_root / condition
        condition_root.mkdir(parents=True, exist_ok=True)
        index.extend([f"## {condition}", ""])
        page_count = (len(images) + args.page_size - 1) // args.page_size
        for page in range(page_count):
            page_name = f"page-{page + 1:02d}.md"
            first = page * args.page_size + 1
            last = min((page + 1) * args.page_size, len(images))
            index.append(f"- [{condition}：图片 {first}–{last}]({condition}/{page_name})")
            selected = images[page * args.page_size:(page + 1) * args.page_size]
            lines = [f"# Experiment B {condition}：第 {page + 1} 页", "", "[返回总目录](../index.md)", ""]
            for image in selected:
                rel = Path("../../generated-assets") / condition / image.name
                lines.extend([f"## {image.stem}", "", f"![{image.name}]({rel.as_posix()})", ""])
            (condition_root / page_name).write_text("\n".join(lines), encoding="utf-8")
    (gallery_root / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"Created B gallery: {gallery_root / 'index.md'}", flush=True)


if __name__ == "__main__":
    main()
