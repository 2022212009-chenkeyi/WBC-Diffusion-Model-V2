#!/usr/bin/env python3
"""Build deterministic, auditable class and attribute condition strings.

Category values are preserved literally from the official WBCAtt+ annotation
CSV. This does not claim that the prompt wording is medically validated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


META_COLUMNS = {
    "relative_path", "img_name", "split", "label", "qc_decision",
    "decision_reason", "sha256_file", "sha256_decoded_rgb_pixels",
    "width", "height", "mode", "mask_mode",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attributes", nargs="*", default=[])
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
    parser.add_argument("--class-filter", help="Optional exact label value from the annotation CSV")
    parser.add_argument("--missing", choices=("error", "unknown", "omit"), default="error")
    parser.add_argument("--prefix", default="peripheral blood smear image")
    args = parser.parse_args()

    rows = read_csv(args.manifest)
    if not rows:
        raise ValueError("Attribute manifest is empty")
    available = set(rows[0]) - META_COLUMNS
    requested = args.attributes
    unknown = sorted(set(requested) - available)
    if unknown:
        raise ValueError(f"Unknown attribute fields {unknown}; available fields: {sorted(available)}")

    output_rows: list[dict[str, str]] = []
    for row in rows:
        if row.get("qc_decision") != "keep":
            continue
        if args.split != "all" and row["split"] != args.split:
            continue
        if args.class_filter and row["label"].strip() != args.class_filter:
            continue
        pieces = [args.prefix.strip(), f"cell_class={row['label'].strip()}"]
        used_attributes: list[str] = []
        for field in requested:
            value = row.get(field, "").strip()
            if not value:
                if args.missing == "error":
                    raise ValueError(f"Missing {field!r} for sample {row['img_name']}")
                if args.missing == "unknown":
                    value = "unknown"
                else:
                    continue
            pieces.append(f"{field}={value}")
            used_attributes.append(field)
        output_rows.append({
            "sample_id": row["img_name"],
            "split": row["split"],
            "class": row["label"],
            "condition_fields": ";".join(["label", *used_attributes]),
            "prompt": "; ".join(pieces),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    class_tag = f"_{args.class_filter.lower()}" if args.class_filter else ""
    condition_tag = f"class_plus_{'_'.join(requested)}" if requested else "class_only"
    output_path = args.output_dir / f"prompts_{args.split}{class_tag}_{condition_tag}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split", "class", "condition_fields", "prompt"])
        writer.writeheader()
        writer.writerows(output_rows)
    metadata = {
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": file_hash(args.manifest),
        "output_file": str(output_path),
        "rows": len(output_rows),
        "split": args.split,
        "class_filter": args.class_filter,
        "attributes": requested,
        "missing_policy": args.missing,
        "prefix": args.prefix,
        "category_values_preserved_literally": True,
        "note": "Prompt serialization is an engineering baseline, not a validated medical-language mapping.",
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
