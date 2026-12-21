#!/usr/bin/env python3
"""Train matched Experiment B with per-image WBCAtt+ cell_size prompts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_SOURCE = REPO_ROOT / "third_party" / "CytoDiff" / "training"
EXPECTED_CLASS = "Eosinophil"
PREFIX = "peripheral blood smear image"
SOURCE_REVISION = "2e6c6715cd82003a399d5253f9aea1af8c2764be"
CLASS_INDEX = 2
EPOCHS = 10
TRAIN_BATCH_SIZE = 1
VALIDATION_BATCH_SIZE = 1
SEED = 2026
RESOLUTION = 512
LEARNING_RATE = 1e-4
LORA_RANK = 16


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Prompt manifest is empty: {path}")
    seen = set()
    for row in rows:
        if row["split"] != split or row["class"] != EXPECTED_CLASS:
            raise ValueError(f"Unexpected split/class in {path}: {row}")
        if row["condition_fields"] != "label;cell_size":
            raise ValueError(f"Expected label;cell_size condition in {path}")
        size = row["prompt"].rsplit("cell_size=", 1)[-1]
        expected = f"{PREFIX}; cell_class={EXPECTED_CLASS}; cell_size={size}"
        if size not in {"big", "small"} or row["prompt"] != expected:
            raise ValueError(f"Unapproved prompt or cell_size value: {row['prompt']}")
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample ID in {path}: {row['sample_id']}")
        seen.add(row["sample_id"])
    return rows


def read_class_only_manifest(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Class-only manifest is empty: {path}")
    seen = set()
    expected_prompt = f"{PREFIX}; cell_class={EXPECTED_CLASS}"
    for row in rows:
        if row["split"] != split or row["class"] != EXPECTED_CLASS:
            raise ValueError(f"Unexpected split/class in class-only manifest: {row}")
        if row["condition_fields"] != "label" or row["prompt"] != expected_prompt:
            raise ValueError(f"Unexpected class-only condition in {path}")
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample ID in {path}: {row['sample_id']}")
        seen.add(row["sample_id"])
    return rows


def stage_rows(rows: list[dict[str, str]], image_root: Path, class_dir: Path) -> None:
    class_dir.mkdir(parents=True, exist_ok=True)
    expected = set()
    for row in rows:
        source = image_root / row["sample_id"]
        if not source.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {source}")
        expected.add(row["sample_id"])
        link = class_dir / row["sample_id"]
        if link.is_symlink() and link.resolve() == source.resolve():
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source)
    actual = {path.name for path in class_dir.iterdir() if path.is_file() or path.is_symlink()}
    for extra in actual - expected:
        path = class_dir / extra
        if path.is_symlink():
            path.unlink()
        else:
            raise FileExistsError(f"Unexpected file in staged dataset: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--class-prompt-manifest", type=Path, required=True)
    parser.add_argument("--model-pin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    image_root = args.image_root.resolve(strict=True)
    train_manifest = args.train_manifest.resolve(strict=True)
    validation_manifest = args.validation_manifest.resolve(strict=True)
    class_manifest = args.class_prompt_manifest.resolve(strict=True)
    model_pin_file = args.model_pin.resolve(strict=True)
    model_pin = json.loads(model_pin_file.read_text(encoding="utf-8"))
    model_path = Path(model_pin["snapshot_path"]).resolve(strict=True)
    if not (model_path / "model_index.json").is_file():
        raise ValueError(f"Pinned model snapshot is not a Diffusers pipeline: {model_path}")

    all_train = read_manifest(train_manifest, "train")
    all_validation = read_manifest(validation_manifest, "validation")
    all_class_train = read_class_only_manifest(class_manifest, "train")
    if len(all_train) != 1871 or len(all_validation) != 314 or len(all_class_train) != 1871:
        raise ValueError(f"Unexpected frozen row counts: B train={len(all_train)}, B validation={len(all_validation)}, A train={len(all_class_train)}")
    if {row["sample_id"] for row in all_train} != {row["sample_id"] for row in all_class_train}:
        raise ValueError("Experiment A and B train sample IDs are not identical")
    if not args.max_train_samples and not args.max_validation_samples and args.epochs != EPOCHS:
        raise ValueError("Formal B must use the same 10-epoch budget as A")
    if args.max_train_samples and args.max_train_samples < 1:
        raise ValueError("max-train-samples must be positive")
    if args.max_validation_samples and args.max_validation_samples < 1:
        raise ValueError("max-validation-samples must be positive")

    train_rows = all_train[:args.max_train_samples] if args.max_train_samples else all_train
    validation_rows = all_validation[:args.max_validation_samples] if args.max_validation_samples else all_validation
    train_counts = Counter(row["prompt"].rsplit("cell_size=", 1)[-1] for row in train_rows)
    validation_counts = Counter(row["prompt"].rsplit("cell_size=", 1)[-1] for row in validation_rows)
    if len(train_rows) == 1871 and train_counts != {"big": 1188, "small": 683}:
        raise ValueError(f"Unexpected frozen train cell_size counts: {dict(train_counts)}")
    if {row["sample_id"] for row in train_rows} & {row["sample_id"] for row in validation_rows}:
        raise ValueError("Train and validation sample IDs overlap")

    output_dir = args.output_dir.resolve()
    runtime_dir = output_dir / "runtime"
    train_stage = output_dir / "input_train" / EXPECTED_CLASS
    validation_stage = output_dir / "input_validation" / EXPECTED_CLASS
    run_output_dir = output_dir / "cytodiff_output"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    stage_rows(train_rows, image_root, train_stage)
    stage_rows(validation_rows, image_root, validation_stage)

    prompt_map = {row["sample_id"]: row["prompt"] for row in [*train_rows, *validation_rows]}
    prompt_map_path = runtime_dir / "prompt_by_image.json"
    prompt_map_path.write_text(json.dumps(prompt_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    local_config = {
        "fewshot_data_dir": {"matek": str(train_stage.parent)},
        "model_dir": {"sd2.1": str(model_path)},
    }
    (runtime_dir / "local.yaml").write_text(yaml.safe_dump(local_config, sort_keys=False), encoding="utf-8")

    sys.path.insert(0, str(TRAINING_SOURCE))
    import util_data
    if util_data.SUBSET_NAMES["matek"][CLASS_INDEX] != EXPECTED_CLASS:
        raise RuntimeError("The pinned CytoDiff class index mapping changed")
    util_data.PROMPTS_BY_CLASS[EXPECTED_CLASS] = train_rows[0]["prompt"]
    os.environ["WBCCYTO_PROMPT_BY_IMAGE"] = str(prompt_map_path)

    try:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        git_dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).splitlines()
    except Exception:
        git_revision, git_dirty = "unavailable", []
    run_record = {
        "experiment_id": "WBC-CYTO-B-001",
        "status": "running",
        "condition": "class_plus_cell_size",
        "class": EXPECTED_CLASS,
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "train_cell_size_counts": dict(train_counts),
        "validation_cell_size_counts": dict(validation_counts),
        "test_split_read": False,
        "train_manifest_sha256": sha256(train_manifest),
        "validation_manifest_sha256": sha256(validation_manifest),
        "class_manifest_sha256": sha256(class_manifest),
        "prompt_map_sha256": sha256(prompt_map_path),
        "validation_selection": "lowest fixed-noise validation denoising loss using the per-image cell_size prompt",
        "validation_preview_prompt": validation_rows[0]["prompt"],
        "seed": SEED,
        "resolution": RESOLUTION,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "epochs": args.epochs,
        "optimizer_updates_per_epoch": len(train_rows),
        "total_optimizer_updates": len(train_rows) * args.epochs,
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "mixed_precision": "fp16",
        "lora_rank": LORA_RANK,
        "gradient_checkpointing": False,
        "train_text_encoder": True,
        "base_model_id": model_pin["repo_id"],
        "base_model_revision": model_pin["revision"],
        "base_model_snapshot": str(model_path),
        "cytodiff_commit": SOURCE_REVISION,
        "local_patch": "DataDreamDataset maps each staged image basename to its WBCAtt+ prompt via WBCCYTO_PROMPT_BY_IMAGE",
        "repository_revision": git_revision,
        "repository_dirty_state": git_dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "smoke_run": bool(args.max_train_samples),
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(run_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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
        f"--checkpointing_steps={len(train_rows)}",
        f"--checkpoints_total_limit={args.epochs}",
        "--dataloader_num_workers=0",
    ]
    try:
        os.chdir(runtime_dir)
        sys.argv = argv
        runpy.run_path(str(TRAINING_SOURCE / "main.py"), run_name="__main__")
        selected_file = next(run_output_dir.rglob("selected_checkpoint.json"))
        run_record["status"] = "completed_training_pending_final_evaluation" if not args.max_train_samples else "smoke_completed"
        run_record["selected_checkpoint"] = json.loads(selected_file.read_text(encoding="utf-8"))
    except Exception as exc:
        run_record["status"] = "failed"
        run_record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run_record["completed"] = run_record["status"] in {"completed_training_pending_final_evaluation", "smoke_completed"}
        metadata_path.write_text(json.dumps(run_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
