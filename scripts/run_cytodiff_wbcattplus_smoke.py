#!/usr/bin/env python3
"""Run a tiny class-only CytoDiff training smoke on WBCAtt+ Eosinophils."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_SOURCE = REPO_ROOT / "third_party" / "CytoDiff" / "training"
EXPECTED_CLASS = "Eosinophil"
EXPECTED_PROMPT = "peripheral blood smear image; cell_class=Eosinophil"
TRAINING_SOURCE_SHA = "2e6c6715cd82003a399d5253f9aea1af8c2764be"
CLASS_INDEX = 2  # Eosinophil in the pinned CytoDiff/Matek class ordering.


def read_manifest(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Prompt manifest is empty: {path}")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"Expected only {split!r} rows in {path}")
        if row.get("class") != EXPECTED_CLASS:
            raise ValueError(f"Expected only {EXPECTED_CLASS!r} rows in {path}")
        if row.get("condition_fields") != "label":
            raise ValueError(f"Expected class-only prompts in {path}")
        if row.get("prompt") != EXPECTED_PROMPT:
            raise ValueError(f"Unexpected prompt template in {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--model-pin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    image_root = args.image_root.resolve(strict=True)
    train_manifest = args.train_manifest.resolve(strict=True)
    validation_manifest = args.validation_manifest.resolve(strict=True)
    model_pin = json.loads(args.model_pin.resolve(strict=True).read_text(encoding="utf-8"))
    model_id = model_pin["repo_id"]
    model_revision = model_pin["revision"]
    model_path = Path(model_pin["snapshot_path"]).resolve(strict=True)
    if not (model_path / "model_index.json").is_file():
        raise ValueError(f"Pinned model snapshot is not a Diffusers pipeline: {model_path}")
    output_dir = args.output_dir.resolve()
    if args.max_train_samples < 2:
        raise ValueError("Smoke must contain at least two train examples")
    train_rows = read_manifest(train_manifest, "train")
    validation_rows = read_manifest(validation_manifest, "validation")
    if len({row["sample_id"] for row in train_rows}) != len(train_rows):
        raise ValueError("Duplicate sample IDs in train prompt manifest")

    selected_rows = train_rows[: args.max_train_samples]
    stage_dir = output_dir / "input" / "Eosinophil"
    runtime_dir = output_dir / "runtime"
    run_output_dir = output_dir / "cytodiff_output"
    stage_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir.mkdir(parents=True, exist_ok=True)

    for row in selected_rows:
        source = image_root / row["sample_id"]
        if not source.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {source}")
        link = stage_dir / row["sample_id"]
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source)

    local_config = {
        "fewshot_data_dir": {"matek": str(stage_dir.parent)},
        "model_dir": {"sd2.1": str(model_path)},
    }
    (runtime_dir / "local.yaml").write_text(
        yaml.safe_dump(local_config, sort_keys=False), encoding="utf-8"
    )

    record = {
        "experiment_id": "WBC-CYTO-A-001-smoke",
        "status": "smoke_not_formal_training",
        "condition": "class_only",
        "class": EXPECTED_CLASS,
        "train_ids": [row["sample_id"] for row in selected_rows],
        "train_manifest_sha256": hashlib.sha256(train_manifest.read_bytes()).hexdigest(),
        "validation_manifest_sha256": hashlib.sha256(validation_manifest.read_bytes()).hexdigest(),
        "validation_prompt": validation_rows[0]["prompt"],
        "test_split_read": False,
        "seed": args.seed,
        "resolution": 512,
        "batch_size": 1,
        "optimizer_updates_expected": len(selected_rows),
        "gradient_checkpointing": False,
        "base_model_id": model_id,
        "base_model_revision": model_revision,
        "base_model_snapshot": str(model_path),
        "cytodiff_commit": TRAINING_SOURCE_SHA,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    sys.path.insert(0, str(TRAINING_SOURCE))
    import util_data  # loaded from the pinned CytoDiff training directory

    if util_data.SUBSET_NAMES["matek"][CLASS_INDEX] != EXPECTED_CLASS:
        raise RuntimeError("The pinned CytoDiff class index mapping changed")
    util_data.PROMPTS_BY_CLASS[EXPECTED_CLASS] = EXPECTED_PROMPT

    argv = [
        str(TRAINING_SOURCE / "main.py"),
        "--dataset=matek",
        f"--n_shot={len(selected_rows)}",
        "--n_template=1",
        "--fewshot_seed=seed0",
        f"--target_class_idx={CLASS_INDEX}",
        f"--pretrained_model_name_or_path={model_path}",
        f"--tokenizer_name={model_path / 'tokenizer'}",
        f"--validation_prompt={validation_rows[0]['prompt']}",
        "--num_validation_images=2",
        "--validation_epochs=1",
        "--resolution=512",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=1",
        "--learning_rate=1e-4",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--num_train_epochs=1",
        "--train_text_encoder=True",
        "--mixed_precision=fp16",
        "--rank=16",
        f"--seed={args.seed}",
        "--report_to=tensorboard",
        f"--output_dir={run_output_dir}",
        "--checkpointing_steps=999999",
        "--dataloader_num_workers=0",
    ]
    old_cwd = Path.cwd()
    try:
        os.chdir(runtime_dir)
        sys.argv = argv
        runpy.run_path(str(TRAINING_SOURCE / "main.py"), run_name="__main__")
        record["status"] = "completed_smoke_not_formal_training"
        (output_dir / "run_metadata.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except Exception:
        record["status"] = "failed_smoke_not_formal_training"
        (output_dir / "run_metadata.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        raise
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
