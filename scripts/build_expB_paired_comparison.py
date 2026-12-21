#!/usr/bin/env python3
"""Build three PNG sheets, each showing three paired B prompt samples."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size: int):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--big-dir", type=Path, default=Path("artifacts/expB/images/big"))
    parser.add_argument("--small-dir", type=Path, default=Path("artifacts/expB/images/small"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/expB/paired_comparison"))
    parser.add_argument("--selection-seed", type=int, default=20261216)
    args = parser.parse_args()
    big_dir, small_dir = args.big_dir.resolve(strict=True), args.small_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    common_seeds = sorted(
        int(p.stem.split("seed-")[-1])
        for p in big_dir.glob("sample-*-seed-*.png")
        if (small_dir / p.name).is_file()
    )
    if len(common_seeds) != 926:
        raise ValueError(f"Expected 926 matched seed pairs, found {len(common_seeds)}")
    chosen = random.Random(args.selection_seed).sample(common_seeds, 9)
    chosen.sort()

    page_width = 2 * 512 + 3 * 36
    margin = 36
    title_height = 76
    row_header = 36
    row_gap = 28
    row_height = row_header + 512 + row_gap
    page_height = title_height + 3 * row_height + margin
    title_font, label_font, seed_font = font(26), font(21), font(17)

    for page_index in range(3):
        canvas = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 22), f"Experiment B paired prompts | page {page_index + 1}/3",
                  fill=(25, 35, 55), font=title_font)
        for row_index in range(3):
            seed = chosen[page_index * 3 + row_index]
            filename = f"sample-{seed - 2026:04d}-seed-{seed}.png"
            y = title_height + row_index * row_height
            draw.text((margin, y), f"Seed {seed}  |  same random seed in both conditions",
                      fill=(55, 55, 55), font=seed_font)
            image_y = y + row_header
            big = Image.open(big_dir / filename).convert("RGB").resize((512, 512))
            small = Image.open(small_dir / filename).convert("RGB").resize((512, 512))
            big_x, small_x = margin, margin * 2 + 512
            draw.text((big_x, image_y - 27), "BIG prompt", fill=(30, 70, 150), font=label_font)
            draw.text((small_x, image_y - 27), "SMALL prompt", fill=(150, 65, 45), font=label_font)
            canvas.paste(big, (big_x, image_y))
            canvas.paste(small, (small_x, image_y))
        canvas.save(output / f"page-{page_index + 1:02d}.png", optimize=True)

    with (output / "selected_seeds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["page", "row", "seed"])
        for i, seed in enumerate(chosen):
            writer.writerow([i // 3 + 1, i % 3 + 1, seed])
    print(f"Created 3 paired comparison PNGs in {output}")
    print("Selected seeds:", ", ".join(map(str, chosen)))


if __name__ == "__main__":
    main()
