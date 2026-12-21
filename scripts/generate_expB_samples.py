#!/usr/bin/env python3
"""Generate paired, fixed-seed Experiment B big/small sample sets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler


PREFIX = "peripheral blood smear image; cell_class=Eosinophil; cell_size="
SEED = 2026
SAMPLE_COUNT = 926
INFERENCE_STEPS = 25
GUIDANCE_SCALE = 7.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-pin", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    pin = json.loads(args.model_pin.resolve(strict=True).read_text(encoding="utf-8"))
    model_path = Path(pin["snapshot_path"]).resolve(strict=True)
    adapter = args.adapter.resolve(strict=True)
    manifest = args.train_manifest.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if not (model_path / "model_index.json").is_file():
        raise ValueError(f"Not a Diffusers model snapshot: {model_path}")
    if not adapter.is_file() or adapter.suffix != ".safetensors":
        raise ValueError(f"Expected selected LoRA safetensors adapter: {adapter}")
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1871 or any(row["split"] != "train" for row in rows):
        raise ValueError("Expected the frozen 1,871-row train prompt manifest")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to mix with existing sample output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16)
    scheduler_args = {}
    if "variance_type" in pipe.scheduler.config:
        variance_type = pipe.scheduler.config.variance_type
        if variance_type in ["learned", "learned_range"]:
            variance_type = "fixed_small"
        scheduler_args["variance_type"] = variance_type
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, **scheduler_args)
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=False)

    metadata = {
        "status": "running", "experiment_id": "WBC-CYTO-B-001",
        "conditions": ["big", "small"], "paired_initial_noise": True,
        "sample_count_per_condition": SAMPLE_COUNT, "seed_start": SEED,
        "inference_steps": INFERENCE_STEPS, "guidance_scale": GUIDANCE_SCALE,
        "base_model_id": pin["repo_id"], "base_model_revision": pin["revision"],
        "adapter": str(adapter), "train_prompt_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "test_split_read": False,
    }
    metadata_path = output_dir / "generation_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        for condition in ("big", "small"):
            prompt = PREFIX + condition
            condition_dir = output_dir / condition
            condition_dir.mkdir()
            records = []
            for start in range(0, SAMPLE_COUNT, args.batch_size):
                count = min(args.batch_size, SAMPLE_COUNT - start)
                seeds = [SEED + index for index in range(start, start + count)]
                generators = [torch.Generator(device="cuda").manual_seed(seed) for seed in seeds]
                with torch.inference_mode():
                    images = pipe(prompt=[prompt] * count, num_inference_steps=INFERENCE_STEPS,
                                  guidance_scale=GUIDANCE_SCALE, generator=generators).images
                for offset, image in enumerate(images):
                    index = start + offset
                    filename = f"sample-{index:04d}-seed-{seeds[offset]}.png"
                    image.save(condition_dir / filename)
                    records.append({"index": index, "seed": seeds[offset], "condition": condition,
                                    "prompt": prompt, "filename": filename})
                print(f"{condition}: generated {start + count}/{SAMPLE_COUNT}", flush=True)
            with (condition_dir / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "seed", "condition", "prompt", "filename"])
                writer.writeheader()
                writer.writerows(records)
        metadata["status"] = "completed"
        metadata["generated_count_per_condition"] = SAMPLE_COUNT
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
