#!/usr/bin/env python3
"""Generate paired, fixed-seed YES/NO samples for one Experiment C variant."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import yaml
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler


REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("C1", "C2"), required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml")
    parser.add_argument("--model-pin", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pin_path = args.model_pin.resolve(strict=True)
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    model_path = Path(pin["snapshot_path"]).resolve(strict=True)
    adapter = args.adapter.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if pin["revision"] != config["model"]["base_model_revision"]:
        raise ValueError("Pinned SD2.1 revision differs from the confirmed C config")
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"Incomplete base model snapshot: {model_path}")
    if not adapter.is_file() or adapter.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected selected LoRA safetensors adapter: {adapter}")
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to mix with existing generation output: {output_dir}")

    gen = config["generation"]
    first_seed, last_seed = map(int, gen["seed_range"])
    sample_count = int(gen["sample_count_per_condition"])
    seeds = list(range(first_seed, last_seed + 1))
    if len(seeds) != sample_count:
        raise ValueError(f"Seed range has {len(seeds)} values, expected {sample_count}")
    prompts = config["conditioning"]["variants"][args.variant]
    conditions = {
        "yes": prompts["monocyte_yes"],
        "no": prompts["monocyte_no"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pipe = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16, local_files_only=True)
    scheduler_args = {}
    variance_type = pipe.scheduler.config.get("variance_type")
    if variance_type in {"learned", "learned_range"}:
        scheduler_args["variance_type"] = "fixed_small"
    elif variance_type:
        scheduler_args["variance_type"] = variance_type
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, **scheduler_args)
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=False)

    metadata = {
        "status": "running", "experiment_id": "WBC-CYTO-C-001", "variant": args.variant,
        "conditions": list(conditions), "paired_initial_noise": True,
        "sample_count_per_condition": sample_count, "seed_range": [first_seed, last_seed],
        "resolution": gen["resolution"], "inference_steps": gen["inference_steps"],
        "guidance_scale": gen["guidance_scale"], "scheduler": gen["scheduler"],
        "base_model_id": pin["repo_id"], "base_model_revision": pin["revision"],
        "adapter": str(adapter), "adapter_sha256": sha256(adapter),
        "config_sha256": sha256(config_path), "test_split_read": False,
    }
    metadata_path = output_dir / "generation_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        for condition, prompt in conditions.items():
            condition_dir = output_dir / condition
            condition_dir.mkdir()
            records = []
            for start in range(0, sample_count, args.batch_size):
                batch_seeds = seeds[start:start + args.batch_size]
                generators = [torch.Generator(device="cuda").manual_seed(seed) for seed in batch_seeds]
                with torch.inference_mode():
                    images = pipe(
                        prompt=[prompt] * len(batch_seeds),
                        num_inference_steps=int(gen["inference_steps"]),
                        guidance_scale=float(gen["guidance_scale"]),
                        generator=generators,
                    ).images
                for offset, image in enumerate(images):
                    index = start + offset
                    filename = f"sample-{index:04d}-seed-{batch_seeds[offset]}.png"
                    image.save(condition_dir / filename)
                    records.append({"index": index, "seed": batch_seeds[offset], "variant": args.variant,
                                    "condition": condition, "prompt": prompt, "filename": filename})
                print(f"{args.variant}-{condition}: generated {start + len(batch_seeds)}/{sample_count}", flush=True)
            with (condition_dir / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        metadata.update({"status": "completed", "generated_count_per_condition": sample_count})
    except Exception as exc:
        metadata.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
