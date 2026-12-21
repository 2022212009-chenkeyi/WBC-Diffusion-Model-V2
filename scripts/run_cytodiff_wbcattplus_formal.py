#!/usr/bin/env python3
"""Train the formal Experiment A class-only model on WBCAtt+ via CytoDiff."""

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
CLASS_INDEX = 2
EPOCHS = 10
TRAIN_BATCH_SIZE = 1
VALIDATION_BATCH_SIZE = 1
SEED = 2026
RESOLUTION = 512
LEARNING_RATE = 1e-4
LORA_RANK = 16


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
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return rows


def stage_rows(rows: list[dict[str, str]], image_root: Path, class_dir: Path) -> None:
    class_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        source = image_root / row["sample_id"]
        if not source.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {source}")
        link = class_dir / row["sample_id"]
        if link.exists() or link.is_symlink():
            if link.is_symlink() and link.resolve() == source.resolve():
                continue
            link.unlink()
        link.symlink_to(source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--model-pin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-validation-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    image_root = args.image_root.resolve(strict=True)
    train_manifest = args.train_manifest.resolve(strict=True)
    validation_manifest = args.validation_manifest.resolve(strict=True)
    model_pin_file = args.model_pin.resolve(strict=True)
    model_pin = json.loads(model_pin_file.read_text(encoding="utf-8"))
    model_path = Path(model_pin["snapshot_path"]).resolve(strict=True)
    if not (model_path / "model_index.json").is_file():
        raise ValueError(f"Pinned model snapshot is not a Diffusers pipeline: {model_path}")

    all_train_rows = read_manifest(train_manifest, "train")
    all_validation_rows = read_manifest(validation_manifest, "validation")
    if len(all_train_rows) != 1871 or len(all_validation_rows) != 314:
        raise ValueError(
            f"Unexpected frozen Eosinophil row counts: train={len(all_train_rows)}, "
            f"validation={len(all_validation_rows)}"
        )
    train_rows = all_train_rows[: args.max_train_samples] if args.max_train_samples else all_train_rows
    validation_rows = (
        all_validation_rows[: args.max_validation_samples]
        if args.max_validation_samples
        else all_validation_rows
    )
    if args.epochs < 1:
        raise ValueError("Epoch count must be at least one")
    train_ids = {row["sample_id"] for row in train_rows}
    validation_ids = {row["sample_id"] for row in validation_rows}
    if train_ids & validation_ids:
        raise ValueError("Train and validation sample IDs overlap")

    output_dir = args.output_dir.resolve()
    train_stage = output_dir / "input_train" / "Eosinophil"
    validation_stage = output_dir / "input_validation" / "Eosinophil"
    runtime_dir = output_dir / "runtime"
    run_output_dir = output_dir / "cytodiff_output"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    stage_rows(train_rows, image_root, train_stage)
    stage_rows(validation_rows, image_root, validation_stage)

    local_config = {
        "fewshot_data_dir": {"matek": str(train_stage.parent)},
        "model_dir": {"sd2.1": str(model_path)},
    }
    (runtime_dir / "local.yaml").write_text(
        yaml.safe_dump(local_config, sort_keys=False), encoding="utf-8"
    )
    updates_per_epoch = (len(train_rows) + TRAIN_BATCH_SIZE - 1) // TRAIN_BATCH_SIZE
    run_record = {
        "experiment_id": "WBC-CYTO-A-001" if not args.max_train_samples else "WBC-CYTO-A-001-selector-smoke",
        "status": "running",
        "condition": "class_only",
        "class": EXPECTED_CLASS,
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "test_split_read": False,
        "train_manifest_sha256": hashlib.sha256(train_manifest.read_bytes()).hexdigest(),
        "validation_manifest_sha256": hashlib.sha256(validation_manifest.read_bytes()).hexdigest(),
        "validation_prompt": validation_rows[0]["prompt"],
        "validation_selection": "lowest fixed-noise denoising loss over all validation rows",
        "validation_generation_images_per_epoch": 4,
        "seed": SEED,
        "resolution": RESOLUTION,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "epochs": args.epochs,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "total_optimizer_updates": updates_per_epoch * args.epochs,
        "selector_smoke": bool(args.max_train_samples),
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "mixed_precision": "fp16",
        "lora_rank": LORA_RANK,
        "gradient_checkpointing": False,
        "train_text_encoder": True,
        "base_model_id": model_pin["repo_id"],
        "base_model_revision": model_pin["revision"],
        "base_model_snapshot": str(model_path),
        "cytodiff_commit": TRAINING_SOURCE_SHA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(run_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    sys.path.insert(0, str(TRAINING_SOURCE))
    import util_data

    if util_data.SUBSET_NAMES["matek"][CLASS_INDEX] != EXPECTED_CLASS:
        raise RuntimeError("The pinned CytoDiff class index mapping changed")
    util_data.PROMPTS_BY_CLASS[EXPECTED_CLASS] = EXPECTED_PROMPT

    argv = [
        str(TRAINING_SOURCE / "main.py"),
        "--dataset=matek",
        f"--n_shot={len(train_rows)}",
        "--n_template=1",
        "--fewshot_seed=seed0",
        f"--target_class_idx={CLASS_INDEX}",
        f"--pretrained_model_name_or_path={model_path}",
        f"--tokenizer_name={model_path / 'tokenizer'}",
        f"--validation_prompt={validation_rows[0]['prompt']}",
        "--num_validation_images=4",
        "--validation_epochs=1",
        f"--validation_data_dir={validation_stage.parent}",
        f"--validation_n_shot={len(validation_rows)}",
        f"--validation_batch_size={VALIDATION_BATCH_SIZE}",
        f"--resolution={RESOLUTION}",
        f"--train_batch_size={TRAIN_BATCH_SIZE}",
        "--gradient_accumulation_steps=1",
        f"--learning_rate={LEARNING_RATE}",
        "--lr_scheduler=cosine",
        "--lr_warmup_steps=100",
        f"--num_train_epochs={args.epochs}",
        "--train_text_encoder=True",
        "--mixed_precision=fp16",
        f"--rank={LORA_RANK}",
        f"--seed={SEED}",
        "--report_to=tensorboard",
        f"--output_dir={run_output_dir}",
        f"--checkpointing_steps={updates_per_epoch}",
        f"--checkpoints_total_limit={args.epochs}",
        "--dataloader_num_workers=0",
    ]
    old_cwd = Path.cwd()
    try:
        os.chdir(runtime_dir)
        sys.argv = argv
        runpy.run_path(str(TRAINING_SOURCE / "main.py"), run_name="__main__")
        selected_file = next(run_output_dir.rglob("selected_checkpoint.json"))
        run_record["status"] = "completed_training_pending_final_evaluation"
        run_record["selected_checkpoint"] = json.loads(
            selected_file.read_text(encoding="utf-8")
        )
    except Exception as exc:
        run_record["status"] = "failed"
        run_record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run_record["completed"] = run_record["status"] == "completed_training_pending_final_evaluation"
        metadata_path.write_text(
            json.dumps(run_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
