#!/usr/bin/env python3
"""Train one full-five-class C1 or C2 model using an isolated run root."""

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


REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "CytoDiff" / "training"
CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
SPLITS = {"train": 6158, "validation": 1028}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_variant_rows(prompt_root: Path, variant: str, split: str) -> list[dict[str, str]]:
    rows = read_csv(prompt_root / f"{variant.lower()}_{split}.csv")
    if len(rows) != (SPLITS[split] if split in SPLITS else 3098):
        raise ValueError(f"Unexpected {variant}/{split} row count: {len(rows)}")
    seen = set()
    for row in rows:
        if row["split"] != split or row["class"] not in CLASSES:
            raise ValueError(f"Unexpected class/split in {variant}/{split}: {row}")
        if row["cytoplasm_vacuole"] not in {"yes", "no"}:
            raise ValueError(f"Invalid Vacuoles label in {variant}/{split}: {row}")
        if int(row["prompt_tokens"]) > 77:
            raise ValueError(f"Prompt exceeds CLIP limit: {row['sample_id']} ({row['prompt_tokens']})")
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate prompt ID in {variant}/{split}: {sample_id}")
        seen.add(sample_id)
    return rows


def verify_both_variants(prompt_root: Path, split: str) -> list[dict[str, str]]:
    short_rows = load_variant_rows(prompt_root, "C1", split)
    visual_rows = load_variant_rows(prompt_root, "C2", split)
    if [r["sample_id"] for r in short_rows] != [r["sample_id"] for r in visual_rows]:
        raise ValueError(f"C1/C2 IDs or order differ in {split}")
    for short, visual in zip(short_rows, visual_rows):
        for field in ("class", "cytoplasm_vacuole"):
            if short[field] != visual[field]:
                raise ValueError(f"C1/C2 labels differ for {short['sample_id']} in {split}")
        if short["class"] != "Monocyte" and short["prompt"] != visual["prompt"]:
            raise ValueError(f"C1/C2 non-Monocyte prompt mismatch: {short['sample_id']}")
    return short_rows


def validate_rows(rows: list[dict[str, str]], split: str, config: dict, image_root: Path) -> dict[str, int]:
    counts = Counter(row["class"] for row in rows)
    expected = config["dataset"]["expected_counts"][split]
    for class_name in CLASSES:
        if counts[class_name] != expected[class_name]:
            raise ValueError(f"Unexpected {split}/{class_name} rows: {counts[class_name]} != {expected[class_name]}")
    missing = [row["sample_id"] for row in rows if not (image_root / row["sample_id"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {split} images, first IDs: {missing[:10]}")
    return dict(counts)


def stage_rows(rows: list[dict[str, str]], image_root: Path, stage_root: Path) -> dict[str, int]:
    stage_root.mkdir(parents=True, exist_ok=True)
    expected_by_class: dict[str, set[str]] = {name: set() for name in CLASSES}
    for row in rows:
        expected_by_class[row["class"]].add(row["sample_id"])
        link = stage_root / row["class"] / row["sample_id"]
        link.parent.mkdir(parents=True, exist_ok=True)
        source = image_root / row["sample_id"]
        if link.is_symlink() and link.resolve() == source.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError(f"Unexpected pre-existing staged path: {link}")
        link.symlink_to(source)
    result = {}
    for class_name, expected_ids in expected_by_class.items():
        class_dir = stage_root / class_name
        actual = {p.name for p in class_dir.iterdir() if p.is_file() or p.is_symlink()} if class_dir.exists() else set()
        if actual != expected_ids:
            raise RuntimeError(f"Stage mismatch for {class_name}: expected={len(expected_ids)}, actual={len(actual)}")
        result[class_name] = len(actual)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("C1", "C2"), required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml")
    parser.add_argument("--prompt-root", type=Path, default=REPO / "data/splits/prompt_manifests/expC")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--model-pin", type=Path, default=Path("/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    prompt_root = args.prompt_root.resolve(strict=True)
    model_pin_path = args.model_pin.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    image_root = (args.image_root or Path(config["dataset"]["image_root"])).resolve(strict=True)
    model_pin = json.loads(model_pin_path.read_text(encoding="utf-8"))
    model_path = Path(model_pin["snapshot_path"]).resolve(strict=True)
    if model_pin.get("revision") != config["model"]["base_model_revision"]:
        raise ValueError("Model pin revision differs from the confirmed C config")
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"Pinned SD2.1 snapshot is incomplete: {model_path}")
    if model_path != Path(config["model"]["base_model_snapshot"]).resolve(strict=True):
        raise ValueError("Resolved model pin path differs from the confirmed C snapshot")

    prompt_sets = {split: verify_both_variants(prompt_root, split) for split in ("train", "validation")}
    selected = {
        split: read_csv(prompt_root / f"{args.variant.lower()}_{split}.csv")
        for split in ("train", "validation")
    }
    train_counts = validate_rows(selected["train"], "train", config, image_root)
    validation_counts = validate_rows(selected["validation"], "validation", config, image_root)
    train_ids = {row["sample_id"] for row in selected["train"]}
    validation_ids = {row["sample_id"] for row in selected["validation"]}
    if train_ids & validation_ids:
        raise ValueError("Train/validation IDs overlap")
    if args.preflight_only:
        print(json.dumps({"status": "preflight_ok_no_training", "variant": args.variant,
                          "train_count_by_class": train_counts, "validation_count_by_class": validation_counts,
                          "train_rows": len(selected["train"]), "validation_rows": len(selected["validation"]),
                          "test_split_read": False,
                          "base_model_revision": model_pin["revision"],
                          "c1_c2_non_monocyte_prompts_match": True}, indent=2), flush=True)
        return

    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --preflight-only is used")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty C output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_stage = output_dir / "input_train"
    validation_stage = output_dir / "input_validation"
    staged_train_counts = stage_rows(selected["train"], image_root, train_stage)
    staged_validation_counts = stage_rows(selected["validation"], image_root, validation_stage)
    for class_name in CLASSES:
        if staged_train_counts[class_name] != train_counts[class_name] or staged_validation_counts[class_name] != validation_counts[class_name]:
            raise RuntimeError(f"Staged loader count mismatch for {class_name}")

    runtime_dir = output_dir / "runtime"
    run_output_dir = output_dir / "cytodiff_output"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    prompt_map = {row["sample_id"]: row["prompt"] for split in ("train", "validation") for row in selected[split]}
    prompt_map_path = runtime_dir / "prompt_by_image.json"
    prompt_map_path.write_text(json.dumps(prompt_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    local_config = {"fewshot_data_dir": {"matek": str(train_stage)}, "model_dir": {"sd2.1": str(model_path)}}
    (runtime_dir / "local.yaml").write_text(yaml.safe_dump(local_config, sort_keys=False), encoding="utf-8")

    sys.path.insert(0, str(UPSTREAM))
    import util_data
    util_data.SUBSET_NAMES["matek"] = list(CLASSES)
    util_data.PROMPTS_BY_CLASS.clear()
    util_data.PROMPTS_BY_CLASS.update({name: "" for name in CLASSES})
    if util_data.SUBSET_NAMES["matek"] != CLASSES:
        raise RuntimeError("C WBCAtt+ five-class map was not installed")
    os.environ["WBCCYTO_PROMPT_BY_IMAGE"] = str(prompt_map_path)

    try:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        git_dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True).splitlines()
    except Exception:
        git_revision, git_dirty = "unavailable", []
    metadata = {
        "experiment_id": config["experiment_id"], "variant": args.variant,
        "status": "training", "class_map": CLASSES,
        "train_count": len(selected["train"]), "train_count_by_class": train_counts,
        "validation_count": len(selected["validation"]), "validation_count_by_class": validation_counts,
        "test_split_read": False,
        "train_prompt_manifest_sha256": sha256(prompt_root / f"{args.variant.lower()}_train.csv"),
        "validation_prompt_manifest_sha256": sha256(prompt_root / f"{args.variant.lower()}_validation.csv"),
        "config_sha256": sha256(config_path), "split_manifest_sha256": config["dataset"]["split_manifest_sha256"],
        "base_model_id": model_pin["repo_id"], "base_model_revision": model_pin["revision"],
        "base_model_snapshot": str(model_path), "cytodiff_commit": config["model"]["source_revision"],
        "fresh_lora_initialization": True, "experiment_a_or_b_adapter_loaded": False,
        "seed": config["training"]["seed"], "resolution": config["training"]["resolution"],
        "epochs": config["training"]["epochs"], "total_optimizer_updates": config["training"]["max_train_steps"],
        "batch_size": config["training"]["batch_size"], "learning_rate": config["training"]["learning_rate"],
        "optimizer": config["training"]["optimizer"], "mixed_precision": config["training"]["precision"],
        "lora_rank": config["model"]["lora_rank"], "train_text_encoder": True,
        "staged_train_counts": staged_train_counts, "staged_validation_counts": staged_validation_counts,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "repository_revision": git_revision,
        "repository_dirty_state": git_dirty,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    training_args = config["training"]
    argv = [
        str(UPSTREAM / "main.py"), "--dataset=matek", f"--n_shot={len(selected['train'])}",
        "--n_template=1", "--fewshot_seed=seed0",
        f"--pretrained_model_name_or_path={model_path}", f"--tokenizer_name={model_path / 'tokenizer'}",
        f"--validation_prompt={selected['validation'][0]['prompt']}", "--num_validation_images=4",
        "--validation_epochs=1", f"--validation_data_dir={validation_stage}",
        f"--validation_n_shot={len(selected['validation'])}",
        f"--validation_batch_size={training_args['validation_batch_size']}",
        f"--resolution={training_args['resolution']}", f"--train_batch_size={training_args['batch_size']}",
        f"--gradient_accumulation_steps={training_args['gradient_accumulation_steps']}",
        f"--learning_rate={training_args['learning_rate']}", f"--lr_scheduler={training_args['lr_scheduler']}",
        f"--lr_warmup_steps={training_args['lr_warmup_steps']}", f"--num_train_epochs={training_args['epochs']}",
        "--train_text_encoder=True", f"--mixed_precision={training_args['precision']}",
        f"--rank={config['model']['lora_rank']}", f"--seed={training_args['seed']}",
        "--report_to=tensorboard", f"--output_dir={run_output_dir}",
        f"--checkpointing_steps={training_args['checkpointing_steps']}",
        f"--checkpoints_total_limit={training_args['checkpoints_total_limit']}",
        f"--dataloader_num_workers={training_args['dataloader_num_workers']}",
    ]
    previous_cwd = Path.cwd()
    try:
        os.chdir(runtime_dir)
        sys.argv = argv
        runpy.run_path(str(UPSTREAM / "main.py"), run_name="__main__")
        selected_checkpoint = next(run_output_dir.rglob("selected_checkpoint.json"))
        metadata["status"] = "completed_training_pending_final_evaluation"
        metadata["selected_checkpoint"] = json.loads(selected_checkpoint.read_text(encoding="utf-8"))
        metadata["selected_checkpoint_path"] = str(selected_checkpoint)
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metadata["completed"] = metadata["status"] == "completed_training_pending_final_evaluation"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.chdir(previous_cwd)


if __name__ == "__main__":
    main()
