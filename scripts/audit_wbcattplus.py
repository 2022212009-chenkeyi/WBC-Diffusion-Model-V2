#!/usr/bin/env python3
"""Full integrity, split, duplicate, and visual-sample audit for WBCAtt+."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


EXPECTED_CLASSES = {"Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pixel_hash(image: Image.Image, size: int | None = None) -> str:
    image = image.convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return sha256_bytes(image.tobytes())


def save_contact_sheets(rows: list[dict[str, str]], root: Path, output: Path, seed: int) -> dict[str, int]:
    rng = random.Random(seed)
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    selected_counts: dict[str, int] = {}
    thumb = 150
    pair_gap = 10
    cell_w = thumb * 2 + pair_gap
    label_h = 36
    margin = 16
    columns = 4
    for label in sorted(by_class):
        candidates = sorted(by_class[label], key=lambda r: r["img_name"])
        chosen = rng.sample(candidates, min(12, len(candidates)))
        selected_counts[label] = len(chosen)
        sheet = Image.new("RGB", (margin * 2 + columns * cell_w, margin * 2 + 3 * (thumb + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chosen):
            x = margin + (index % columns) * cell_w
            y = margin + (index // columns) * (thumb + label_h)
            with Image.open(root / row["img_name"]) as src:
                rgb = ImageOps.fit(src.convert("RGB"), (thumb, thumb), method=Image.Resampling.LANCZOS)
            mask_path = root / (Path(row["img_name"]).stem + "_mask.png")
            with Image.open(mask_path) as mask_src:
                mask_gray = ImageOps.fit(mask_src.convert("L"), (thumb, thumb), method=Image.Resampling.NEAREST)
                low, high = mask_gray.getextrema()
                if high > low:
                    mask_gray = mask_gray.point(lambda value: round((value - low) * 255 / (high - low)))
                mask = mask_gray
            sheet.paste(rgb, (x, y))
            sheet.paste(mask.convert("RGB"), (x + thumb + pair_gap, y))
            short = row["img_name"]
            draw.text((x, y + thumb + 2), f"{short}\nIMG | MASK", fill="black", font=font)
        sheet.save(output / f"{label.lower()}_image_mask_contact_sheet.jpg", quality=92)
    return selected_counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raabin-manifest", type=Path)
    parser.add_argument("--raabin-root", type=Path)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()

    root, output = args.root, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.annotations)
    all_jpgs = sorted(root.glob("*.jpg"))
    all_masks = sorted(root.glob("*_mask.png"))
    by_name = {row["img_name"]: row for row in rows}
    errors: list[dict[str, str]] = []
    summaries: list[dict[str, object]] = []
    source_pixel_hashes: dict[str, list[str]] = defaultdict(list)
    cross_split_hashes: dict[str, set[str]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    image_hashes: dict[str, str] = {}

    if set(by_name) != {path.name for path in all_jpgs}:
        errors.append({"kind": "annotation_file_set_mismatch", "detail": f"csv={len(by_name)} jpg={len(all_jpgs)}"})
    if len(rows) != len(by_name):
        errors.append({"kind": "duplicate_annotation_rows", "detail": str(len(rows) - len(by_name))})
    if len(all_jpgs) != len(all_masks):
        errors.append({"kind": "image_mask_count_mismatch", "detail": f"jpg={len(all_jpgs)} mask={len(all_masks)}"})

    for index, path in enumerate(all_jpgs, 1):
        row = by_name.get(path.name)
        if row is None:
            continue
        mask_path = root / (path.stem + "_mask.png")
        try:
            with Image.open(path) as image:
                mode, original_size, fmt = image.mode, image.size, image.format
                image.verify()
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
                p_hash = sha256_bytes(rgb.tobytes())
                image_hashes[path.name] = p_hash
                source_pixel_hashes[p_hash].append(path.name)
                cross_split_hashes[sha256_bytes(rgb.resize((256, 256), Image.Resampling.LANCZOS).tobytes())].add(row["split"])
                mode_counts[mode] += 1
                size_counts[f"{original_size[0]}x{original_size[1]}"] += 1
            if not mask_path.is_file():
                raise FileNotFoundError(f"matching mask missing: {mask_path.name}")
            with Image.open(mask_path) as mask:
                mask_mode, mask_size, mask_fmt = mask.mode, mask.size, mask.format
                mask.verify()
            with Image.open(mask_path) as mask:
                mask.load()
            if original_size != mask_size:
                errors.append({"kind": "image_mask_size_mismatch", "detail": f"{path.name}: {original_size} != {mask_size}"})
            if fmt != "JPEG" or mask_fmt != "PNG":
                errors.append({"kind": "unexpected_format", "detail": f"{path.name}: {fmt}; mask={mask_fmt}"})
            source_split = row["split"].strip().lower()
            if source_split == "val":
                source_split = "validation"
            if source_split not in {"train", "validation", "test"}:
                errors.append({"kind": "unknown_split", "detail": f"{path.name}: {row['split']}"})
            if row["label"] not in EXPECTED_CLASSES:
                errors.append({"kind": "unknown_class", "detail": f"{path.name}: {row['label']}"})
            split_counts[source_split] += 1
            class_counts[row["label"]] += 1
            summaries.append({
                "img_name": path.name, "relative_path": path.name, "split": source_split,
                "label": row["label"], "qc_decision": "keep",
                "width": original_size[0], "height": original_size[1], "mode": mode,
                "mask_mode": mask_mode, "sha256_file": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sha256_decoded_rgb_pixels": p_hash,
            })
        except Exception as exc:
            errors.append({"kind": "decode_or_pair_error", "detail": f"{path.name}: {type(exc).__name__}: {exc}"})
        if index % 1000 == 0:
            print(f"checked_images={index}/{len(all_jpgs)}", flush=True)

    dupes = {digest: names for digest, names in source_pixel_hashes.items() if len(names) > 1}
    split_overlap = [digest for digest, splits in cross_split_hashes.items() if len(splits) > 1]
    cross_raabin = {"checked": False, "matched_resized_pixel_hashes": 0, "errors": []}
    if args.raabin_manifest and args.raabin_root:
        cross_raabin["checked"] = True
        raabin_hashes: set[str] = set()
        for row in read_csv(args.raabin_manifest):
            if row.get("qc_decision", "keep") != "keep":
                continue
            image_path = args.raabin_root / row["relative_path"]
            try:
                with Image.open(image_path) as image:
                    image.load()
                    raabin_hashes.add(pixel_hash(image, 256))
            except Exception as exc:
                cross_raabin["errors"].append(f"{image_path}: {type(exc).__name__}: {exc}")
        cross_raabin["matched_resized_pixel_hashes"] = len(set(cross_split_hashes).intersection(raabin_hashes))

    with (output / "wbcattplus_verified_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["img_name", "relative_path", "split", "label", "qc_decision", "width", "height", "mode", "mask_mode", "sha256_file", "sha256_decoded_rgb_pixels"])
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "wbcattplus_audit_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["kind", "detail"])
        writer.writeheader()
        writer.writerows(errors)
    contact_sheets = save_contact_sheets(rows, root, output / "contact_sheets", args.seed)
    manifest_hash = hashlib.sha256((output / "wbcattplus_verified_manifest.csv").read_bytes()).hexdigest()
    report = {
        "root": str(root), "annotations": str(args.annotations), "image_count": len(all_jpgs),
        "mask_count": len(all_masks), "annotation_rows": len(rows), "decoded_manifest_rows": len(summaries),
        "split_counts": dict(sorted(split_counts.items())), "class_counts": dict(sorted(class_counts.items())),
        "image_mode_counts": dict(sorted(mode_counts.items())), "top_20_sizes": size_counts.most_common(20),
        "exact_duplicate_pixel_groups": len(dupes), "exact_duplicate_images": sum(len(names) for names in dupes.values()),
        "cross_split_exact_resized_duplicate_hashes": len(split_overlap),
        "cross_raabin_exact_resized_duplicate_hashes": cross_raabin,
        "contact_sheet_samples_per_class": contact_sheets, "errors": len(errors),
        "manifest_sha256": manifest_hash, "manifest": str(output / "wbcattplus_verified_manifest.csv"),
    }
    (output / "wbcattplus_audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "wbcattplus_exact_duplicate_groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sha256_decoded_rgb_pixels", "img_name"])
        for digest, names in sorted(dupes.items()):
            for name in sorted(names):
                writer.writerow([digest, name])
    print(json.dumps(report, indent=2), flush=True)
    return 0 if not errors and len(summaries) == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
