#!/usr/bin/env python3
"""Build a deterministic train/validation spot-check sheet for cell_size context."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def spread(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    rows = sorted(rows, key=lambda row: row["img_name"])
    if len(rows) <= count:
        return rows
    indices = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]
    return [rows[index] for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=5)
    args = parser.parse_args()
    image_root = args.image_root.resolve(strict=True)
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    with args.manifest.resolve(strict=True).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["qc_decision"] != "keep" or row["label"] != "Eosinophil":
                continue
            if row["split"] in {"train", "validation"} and row["cell_size"] in {"big", "small"}:
                groups.setdefault((row["split"], row["cell_size"]), []).append(row)

    chosen = []
    for split in ("train", "validation"):
        for value in ("big", "small"):
            group = spread(groups[(split, value)], args.per_group)
            chosen.extend(group)
    tile_w, tile_h, caption_h = 260, 260, 44
    columns = 5
    rows_count = (len(chosen) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows_count * (tile_h + caption_h)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for index, row in enumerate(chosen):
        x = (index % columns) * tile_w
        y = (index // columns) * (tile_h + caption_h)
        path = image_root / row["img_name"]
        with Image.open(path) as image:
            image = image.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            sheet.paste(image, (x, y))
        draw.text((x + 3, y + tile_h + 2), f"{row['split']} | {row['cell_size']}", fill="black", font=font)
        draw.text((x + 3, y + tile_h + 21), row["img_name"], fill="black", font=font)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(f"Wrote {len(chosen)} images ({args.per_group} per split/value group): {args.output}")
    print("This is a visual context spot-check, not a relabeling or clinical validation.")


if __name__ == "__main__":
    main()
