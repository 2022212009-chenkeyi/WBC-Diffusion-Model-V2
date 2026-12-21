#!/usr/bin/env python3
"""Build and validate per-image C1/C2 prompts from the frozen WBCAtt+ manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml
from transformers import AutoTokenizer


SPLITS = ("train", "validation", "test")
CLASS_ORDER = ("Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def class_prompt(class_name: str, value: str, config: dict) -> str:
    if class_name == "Monocyte":
        key = "monocyte_yes" if value == "yes" else "monocyte_no"
        return config["conditioning"]["variants"]["C1"][key]
    template = config["conditioning"]["non_monocyte_template"][value]
    return template.format(class_lower=class_name.lower())


def make_prompt(class_name: str, value: str, variant: str, config: dict) -> str:
    if class_name == "Monocyte":
        key = "monocyte_yes" if value == "yes" else "monocyte_no"
        return config["conditioning"]["variants"][variant][key]
    template = config["conditioning"]["non_monocyte_template"][value]
    return template.format(class_lower=class_name.lower())


def validate_source(rows: list[dict[str, str]], config: dict) -> None:
    if not rows:
        raise ValueError("Frozen attribute manifest is empty")
    seen: set[str] = set()
    split_counts: Counter[str] = Counter()
    class_split: Counter[tuple[str, str]] = Counter()
    for row in rows:
        sample_id = row["img_name"].strip()
        split = row["split"].strip()
        class_name = row["label"].strip()
        value = row["cytoplasm_vacuole"].strip().lower()
        if row.get("qc_decision") != "keep":
            raise ValueError(f"Input must be prefiltered to kept rows; got {sample_id}: {row.get('qc_decision')}")
        if not sample_id or sample_id in seen:
            raise ValueError(f"Empty or duplicate image ID: {sample_id!r}")
        seen.add(sample_id)
        if split not in SPLITS or class_name not in CLASS_ORDER:
            raise ValueError(f"Unexpected split/class: {sample_id}: {split}/{class_name}")
        if value not in {"yes", "no"}:
            raise ValueError(f"Missing/invalid cytoplasm_vacuole label for {sample_id}: {value!r}")
        split_counts[split] += 1
        class_split[(split, class_name)] += 1

    expected_split = config["dataset"]["expected_total"]
    expected_class = config["dataset"]["expected_counts"]
    for split in SPLITS:
        if split_counts[split] != expected_split[split]:
            raise ValueError(f"Unexpected {split} total: {split_counts[split]} != {expected_split[split]}")
        for class_name in CLASS_ORDER:
            got = class_split[(split, class_name)]
            expected = expected_class[split][class_name]
            if got != expected:
                raise ValueError(f"Unexpected {split}/{class_name}: {got} != {expected}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/attribute_audit/wbcattplus_attribute_manifest.csv"))
    parser.add_argument("--tokenizer", type=Path, default=Path("/projects/keyi005ssd/hf-cache/models--sd2-community--stable-diffusion-2-1-base/snapshots/4e63672c03103b6c636b8fb4119ba982469b2955/tokenizer"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits/prompt_manifests/expC"))
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    tokenizer_path = args.tokenizer.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty prompt output directory: {output_dir}")
    all_rows = read_rows(manifest_path)
    excluded_rows = [row for row in all_rows if row.get("qc_decision") == "exclude_exact_pixel_duplicate"]
    invalid_qc = [row for row in all_rows if row.get("qc_decision") not in {"keep", "exclude_exact_pixel_duplicate"}]
    if invalid_qc:
        raise ValueError(f"Unexpected duplicate-QC values: {invalid_qc[:3]}")
    rows = [row for row in all_rows if row.get("qc_decision") == "keep"]
    validate_source(rows, config)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    max_tokens = int(config["conditioning"]["clip_max_tokens"])
    if tokenizer.model_max_length != max_tokens:
        raise ValueError(f"Tokenizer max length mismatch: {tokenizer.model_max_length} != config {max_tokens}")

    generated: dict[str, dict[str, list[dict[str, str]]]] = {"C1": {}, "C2": {}}
    counts_by_variant: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for variant in ("C1", "C2"):
        counts_by_variant[variant] = {}
        for split in SPLITS:
            selected = [row for row in rows if row["split"] == split]
            output_rows = []
            counts: Counter[tuple[str, str, str]] = Counter()
            for row in selected:
                class_name = row["label"].strip()
                value = row["cytoplasm_vacuole"].strip().lower()
                prompt = make_prompt(class_name, value, variant, config)
                token_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
                token_count = len(token_ids)
                if token_count > max_tokens:
                    raise ValueError(f"Prompt has {token_count} tokens (> {max_tokens}) for {row['img_name']}: {prompt}")
                output_rows.append({
                    "sample_id": row["img_name"], "split": split, "class": class_name,
                    "cytoplasm_vacuole": value, "prompt": prompt, "prompt_tokens": str(token_count),
                })
                counts[(class_name, value, "count")] += 1
            generated[variant][split] = output_rows
            counts_by_variant[variant][split] = {
                cls: {value: counts[(cls, value, "count")] for value in ("yes", "no")}
                for cls in CLASS_ORDER
            }

    for split in SPLITS:
        c1 = {r["sample_id"]: r["prompt"] for r in generated["C1"][split] if r["class"] != "Monocyte"}
        c2 = {r["sample_id"]: r["prompt"] for r in generated["C2"][split] if r["class"] != "Monocyte"}
        if c1 != c2:
            raise ValueError(f"C1/C2 non-Monocyte prompts differ in {split}")
        if len(c1) + sum(r["class"] == "Monocyte" for r in generated["C1"][split]) != config["dataset"]["expected_total"][split]:
            raise ValueError(f"Prompt coverage mismatch for {split}")

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "experiment_id": config["experiment_id"], "status": "prompts_prepared_and_validated",
        "config_path": str(config_path), "config_sha256": sha256(config_path),
        "attribute_manifest": str(manifest_path), "attribute_manifest_sha256": sha256(manifest_path),
        "source_manifest_rows": len(all_rows), "kept_rows_after_frozen_duplicate_qc": len(rows),
        "excluded_exact_duplicate_rows": len(excluded_rows),
        "split_manifest_sha256": config["dataset"]["split_manifest_sha256"],
        "tokenizer_path": str(tokenizer_path), "tokenizer_model_max_length": max_tokens,
        "prompt_rows_by_variant_and_split": {
            variant: {split: len(generated[variant][split]) for split in SPLITS}
            for variant in ("C1", "C2")
        },
        "class_value_counts_by_variant_and_split": counts_by_variant,
        "non_monocyte_prompts_identical_across_variants": True,
        "all_prompts_at_or_below_clip_limit": True,
        "missing_or_invalid_attribute_labels": 0,
    }
    prompt_hashes = {}
    for variant in ("C1", "C2"):
        for split in SPLITS:
            name = f"{variant.lower()}_{split}.csv"
            destination = output_dir / name
            with destination.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["sample_id", "split", "class", "cytoplasm_vacuole", "prompt", "prompt_tokens"])
                writer.writeheader()
                writer.writerows(generated[variant][split])
            prompt_hashes[name] = sha256(destination)
    metadata["prompt_manifest_sha256"] = prompt_hashes
    (output_dir / "prompt_build_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
