#!/usr/bin/env python3
"""Assess a fixed mask-derived cell-size proxy on Eosinophil validation only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


VALUES = ["big", "small"]


def read_validation(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["split"] == "validation"
            and row["qc_decision"] == "keep"
            and row["label"] == "Eosinophil"
        ]
    if len(rows) != 314:
        raise ValueError(f"Expected 314 kept validation Eosinophils, got {len(rows)}")
    return rows


def diameter(area: int) -> float:
    return math.sqrt(4.0 * area / math.pi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    image_root = args.image_root.resolve(strict=True)
    rows = read_validation(manifest)
    structure = np.ones((3, 3), dtype=np.uint8)  # 8-connected components
    classes = ["big", "small"]
    class_idx = {value: index for index, value in enumerate(classes)}
    matrix = [[0, 0], [0, 0]]
    ratios = {value: [] for value in classes}
    records = []
    failures = Counter()

    for row in rows:
        mask_path = image_root / row["img_name"].replace(".jpg", "_mask.png")
        if not mask_path.is_file():
            failures["missing_mask"] += 1
            continue
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"))
        if mask.shape != (360, 360):
            failures["wrong_size"] += 1
            continue
        unique = set(np.unique(mask).tolist())
        if not unique <= set(range(6)):
            failures["unknown_mask_values"] += 1
            continue

        # Official semantic classes: 1=cytoplasm, 2=nucleus, 4=RBC,
        # 5=vacuole. Include vacuole pixels inside the WBC outline area.
        wbc = np.isin(mask, [1, 2, 5])
        rbc = mask == 4
        wbc_labels, wbc_count = ndimage.label(wbc, structure=structure)
        rbc_labels, rbc_count = ndimage.label(rbc, structure=structure)
        if wbc_count == 0:
            failures["no_wbc_component"] += 1
            continue
        wbc_sizes = np.bincount(wbc_labels.ravel())
        wbc_sizes[0] = 0
        wbc_id = int(wbc_sizes.argmax())
        wbc_area = int(wbc_sizes[wbc_id])
        wbc_y, wbc_x = ndimage.center_of_mass(wbc_labels == wbc_id)
        wbc_diameter = diameter(wbc_area)

        rbc_sizes = np.bincount(rbc_labels.ravel())
        rbc_sizes[0] = 0
        rbc_ids = [int(idx) for idx in range(1, min(len(rbc_sizes), rbc_count + 1)) if rbc_sizes[idx] >= 20]
        local = []
        for rbc_id in rbc_ids:
            rbc_y, rbc_x = ndimage.center_of_mass(rbc_labels == rbc_id)
            rbc_diameter = diameter(int(rbc_sizes[rbc_id]))
            center_distance = math.hypot(rbc_y - wbc_y, rbc_x - wbc_x)
            # A fixed local neighborhood, defined before looking at outcomes.
            if center_distance <= 2.5 * (wbc_diameter + rbc_diameter):
                local.append((center_distance, rbc_diameter, rbc_id))
        local.sort()
        if len(local) < 3:
            failures["fewer_than_three_neighboring_rbcs"] += 1
            continue
        nearest = local[:5]
        median_rbc_diameter = float(np.median([item[1] for item in nearest]))
        ratio = wbc_diameter / median_rbc_diameter
        predicted = "big" if ratio > 2.0 else "small"
        truth = row["cell_size"]
        if truth not in class_idx:
            failures["missing_or_unknown_size_label"] += 1
            continue
        matrix[class_idx[truth]][class_idx[predicted]] += 1
        ratios[truth].append(ratio)
        records.append({
            "img_name": row["img_name"],
            "true_cell_size": truth,
            "predicted_by_mask_ratio": predicted,
            "wbc_to_median_local_rbc_diameter_ratio": ratio,
            "neighboring_rbc_components_used": len(nearest),
            "wbc_component_count": int(wbc_count),
        })
        if wbc_count != 1:
            failures["multiple_wbc_components"] += 1

    total = sum(sum(line) for line in matrix)
    correct = matrix[0][0] + matrix[1][1]
    per_value = {}
    f1s = []
    for idx, value in enumerate(classes):
        tp = matrix[idx][idx]
        support = sum(matrix[idx])
        predicted_count = sum(matrix[line][idx] for line in range(2))
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_value[value] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_scored": support,
            "median_mask_ratio": float(np.median(ratios[value])) if ratios[value] else None,
        }

    result = {
        "status": "completed_validation_audit",
        "split": "validation_only",
        "class": "Eosinophil",
        "rows": len(rows),
        "scored": total,
        "coverage": total / len(rows),
        "known_mask_mapping": {"0": "others", "1": "cytoplasm", "2": "nucleus", "3": "platelets", "4": "RBC", "5": "vacuoles"},
        "fixed_proxy": "8-connected WBC area=(cytoplasm+nucleus+vacuoles); equivalent diameter compared with median equivalent diameter of up to 5 nearest local 8-connected RBC components (area>=20 pixels); big iff ratio>2; no threshold tuning",
        "accuracy": correct / total if total else None,
        "macro_f1": sum(f1s) / 2 if total else None,
        "per_value": per_value,
        "confusion_matrix_rows_true_columns_predicted": matrix,
        "unscored_reasons": dict(failures),
        "limitation": "Semantic masks are not instance masks. Touching/fragmented RBCs can merge or split; this proxy must not be used for generated images without a validated segmenter and visual review.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    if records:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
