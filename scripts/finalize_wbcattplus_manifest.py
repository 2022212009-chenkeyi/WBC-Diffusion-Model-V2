#!/usr/bin/env python3
"""Normalize WBCAtt+ splits and exclude exact-pixel duplicates without leakage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


CLASS_ORDER = ("Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil")
SPLIT_ORDER = ("train", "validation", "test")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--duplicate-csv", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.audit_manifest)
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    source_counts: Counter[str] = Counter()
    for row in rows:
        split = row["split"].strip().lower()
        if split == "val":
            split = "validation"
        if split not in SPLIT_ORDER:
            raise ValueError(f"Unexpected split for {row['img_name']}: {row['split']}")
        row["split"] = split
        row["relative_path"] = row["img_name"]
        row["label"] = row["label"].strip()
        digest = row.get("sha256_decoded_rgb_pixels", "")
        if not digest:
            raise ValueError(f"Missing decoded-pixel hash for {row['img_name']}")
        groups[digest].append(row)
        source_counts[split] += 1

    # Keep the test copy as the reference whenever an exact duplicate crosses splits.
    # Within one split, keep the lexically first filename for reproducibility.
    split_priority = {"test": 0, "validation": 1, "train": 2}
    duplicate_rows: list[dict[str, str]] = []
    manifest_rows: list[dict[str, str]] = []
    for members in groups.values():
        ordered = sorted(members, key=lambda row: (split_priority[row["split"]], row["img_name"]))
        keep = ordered[0]
        for row in ordered:
            output_row = {
                "relative_path": row["relative_path"],
                "img_name": row["img_name"],
                "split": row["split"],
                "label": row["label"],
                "qc_decision": "keep" if row is keep else "exclude_exact_pixel_duplicate",
                "decision_reason": (
                    "Unique decoded RGB pixels in the full WBCAtt+ image set."
                    if row is keep
                    else f"Exact decoded-pixel duplicate of {keep['img_name']} ({keep['split']}); excluded to prevent duplicate weighting or cross-split leakage."
                ),
                "sha256_file": row.get("sha256_file", ""),
                "sha256_decoded_rgb_pixels": row["sha256_decoded_rgb_pixels"],
                "width": row.get("width", ""),
                "height": row.get("height", ""),
                "mode": row.get("mode", ""),
                "mask_mode": row.get("mask_mode", ""),
            }
            manifest_rows.append(output_row)
            if row is not keep:
                duplicate_rows.append({**output_row, "kept_copy": keep["img_name"], "kept_split": keep["split"]})

    manifest_rows.sort(key=lambda row: (SPLIT_ORDER.index(row["split"]), row["label"], row["relative_path"]))
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "relative_path", "img_name", "split", "label", "qc_decision", "decision_reason",
        "sha256_file", "sha256_decoded_rgb_pixels", "width", "height", "mode", "mask_mode",
    ]
    with args.output_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    duplicate_fields = fields + ["kept_copy", "kept_split"]
    with args.duplicate_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=duplicate_fields)
        writer.writeheader()
        writer.writerows(duplicate_rows)

    kept = [row for row in manifest_rows if row["qc_decision"] == "keep"]
    kept_counts = Counter(row["split"] for row in kept)
    class_counts = {split: {label: sum(row["split"] == split and row["label"] == label for row in kept) for label in CLASS_ORDER} for split in SPLIT_ORDER}
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for row in kept:
        hash_splits[row["sha256_decoded_rgb_pixels"]].add(row["split"])
    remaining_cross_split_duplicates = sum(len(splits) > 1 for splits in hash_splits.values())
    manifest_digest = hashlib.sha256(args.output_manifest.read_bytes()).hexdigest()
    report = {
        "input_audit_manifest": str(args.audit_manifest),
        "manifest": str(args.output_manifest),
        "manifest_sha256": manifest_digest,
        "source_rows": len(rows),
        "source_split_counts": dict(source_counts),
        "exact_duplicate_groups": sum(len(members) > 1 for members in groups.values()),
        "excluded_duplicate_rows": len(duplicate_rows),
        "excluded_rows_by_split": dict(Counter(row["split"] for row in duplicate_rows)),
        "kept_rows": len(kept),
        "kept_split_counts": dict(kept_counts),
        "kept_class_counts": class_counts,
        "remaining_exact_cross_split_duplicate_groups": remaining_cross_split_duplicates,
        "duplicate_decisions": str(args.duplicate_csv),
        "note": "Source CSV uses 'val'; normalized to 'validation'. Exact decoded RGB-pixel duplicates are excluded deterministically. Full test references take priority when a group crosses splits.",
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if remaining_cross_split_duplicates:
        raise RuntimeError("Exact cross-split duplicates remain after finalization")
    if kept_counts != Counter({"train": 6158, "validation": 1028, "test": 3098}):
        raise RuntimeError(f"Unexpected deduplicated split counts: {dict(kept_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
