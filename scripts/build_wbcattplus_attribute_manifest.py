#!/usr/bin/env python3
"""Join official WBCAtt+ attributes to the frozen, deduplicated split manifest.

The script preserves the dataset's literal attribute strings. Missing values are
counted explicitly and are never converted to negative labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path


META_COLUMNS = {"img_name", "path", "split"}
SPLITS = ("train", "validation", "test")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def normalized_split(value: str) -> str:
    value = value.strip().lower()
    return "validation" if value == "val" else value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    annotation_rows = read_csv(args.annotations)
    manifest_rows = read_csv(args.split_manifest)
    if not annotation_rows or not manifest_rows:
        raise ValueError("Annotations and split manifest must both contain rows")

    annotation_fields = list(annotation_rows[0])
    required = {"img_name", "label", "split"}
    if not required.issubset(annotation_fields):
        raise ValueError(f"Official annotation schema is missing {sorted(required - set(annotation_fields))}")
    attribute_fields = [name for name in annotation_fields if name not in META_COLUMNS | {"label"}]
    if not attribute_fields:
        raise ValueError("No attribute columns found in the official annotation schema")

    annotations: dict[str, dict[str, str]] = {}
    for row in annotation_rows:
        key = row["img_name"].strip()
        if key in annotations:
            raise ValueError(f"Duplicate annotation key: {key}")
        row["img_name"] = key
        row["split"] = normalized_split(row["split"])
        annotations[key] = row

    manifest_keys = [row.get("img_name", "").strip() for row in manifest_rows]
    if len(manifest_keys) != len(set(manifest_keys)):
        raise ValueError("Frozen manifest has duplicate img_name values")
    if set(manifest_keys) != set(annotations):
        missing = sorted(set(manifest_keys) - set(annotations))
        extra = sorted(set(annotations) - set(manifest_keys))
        raise ValueError(f"Annotation/manifest key mismatch: missing_annotations={missing[:5]}, extra_annotations={extra[:5]}")

    joined: list[dict[str, str]] = []
    for source in manifest_rows:
        key = source["img_name"].strip()
        label = annotations[key]
        manifest_split = normalized_split(source["split"])
        if manifest_split != label["split"]:
            raise ValueError(f"Split disagreement for {key}: manifest={manifest_split}, annotation={label['split']}")
        if source["label"].strip() != label["label"].strip():
            raise ValueError(f"Class disagreement for {key}: manifest={source['label']}, annotation={label['label']}")
        record = dict(source)
        record["split"] = manifest_split
        for field in attribute_fields:
            record[field] = label[field].strip()
        joined.append(record)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_fields = list(manifest_rows[0]) + [name for name in annotation_fields if name not in META_COLUMNS | {"label"}]
    output_path = args.output_dir / "wbcattplus_attribute_manifest.csv"
    write_csv(output_path, joined, output_fields)

    kept = [row for row in joined if row.get("qc_decision") == "keep"]
    class_distribution_rows: list[dict[str, str]] = []
    for split in SPLITS:
        split_rows = [row for row in kept if row["split"] == split]
        counts = Counter(row["label"] for row in split_rows)
        for label, count in sorted(counts.items()):
            class_distribution_rows.append({
                "split": split,
                "class": label,
                "count": str(count),
                "denominator": str(len(split_rows)),
                "fraction": f"{count / len(split_rows):.8f}" if split_rows else "",
            })
    write_csv(
        args.output_dir / "class_distribution.csv",
        class_distribution_rows,
        ["split", "class", "count", "denominator", "fraction"],
    )

    distribution_rows: list[dict[str, str]] = []
    for split in SPLITS:
        split_rows = [row for row in kept if row["split"] == split]
        for field in attribute_fields:
            values = Counter(row[field] if row[field] else "<MISSING>" for row in split_rows)
            for value, count in sorted(values.items()):
                distribution_rows.append({
                    "split": split,
                    "attribute": field,
                    "value": value,
                    "count": str(count),
                    "denominator": str(len(split_rows)),
                    "fraction": f"{count / len(split_rows):.8f}" if split_rows else "",
                })
    write_csv(
        args.output_dir / "attribute_distribution.csv",
        distribution_rows,
        ["split", "attribute", "value", "count", "denominator", "fraction"],
    )

    cooccurrence_rows: list[dict[str, str]] = []
    for split in SPLITS:
        split_rows = [row for row in kept if row["split"] == split]
        for field_a, field_b in itertools.combinations(attribute_fields, 2):
            counts = Counter(
                (row[field_a] or "<MISSING>", row[field_b] or "<MISSING>")
                for row in split_rows
            )
            for (value_a, value_b), count in sorted(counts.items()):
                cooccurrence_rows.append({
                    "split": split,
                    "attribute_1": field_a,
                    "value_1": value_a,
                    "attribute_2": field_b,
                    "value_2": value_b,
                    "count": str(count),
                    "denominator": str(len(split_rows)),
                })
    write_csv(
        args.output_dir / "attribute_cooccurrence.csv",
        cooccurrence_rows,
        ["split", "attribute_1", "value_1", "attribute_2", "value_2", "count", "denominator"],
    )

    summary = {
        "source_annotations": str(args.annotations),
        "source_annotations_sha256": sha256_file(args.annotations),
        "source_split_manifest": str(args.split_manifest),
        "source_split_manifest_sha256": sha256_file(args.split_manifest),
        "annotation_rows": len(annotation_rows),
        "manifest_rows": len(manifest_rows),
        "kept_rows": len(kept),
        "excluded_duplicate_rows": len(joined) - len(kept),
        "attribute_fields": attribute_fields,
        "kept_counts_by_split": {split: sum(row["split"] == split for row in kept) for split in SPLITS},
        "class_counts_by_split": {
            split: dict(sorted(Counter(row["label"] for row in kept if row["split"] == split).items()))
            for split in SPLITS
        },
        "missing_values_by_attribute_and_split": {
            split: {
                field: sum(not row[field] for row in kept if row["split"] == split)
                for field in attribute_fields
            }
            for split in SPLITS
        },
        "output_manifest": str(output_path),
        "note": "Official label strings are preserved. Empty attributes remain missing, not negative. Attribute counts exclude exact-duplicate rows marked for exclusion.",
    }
    (args.output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
