#!/usr/bin/env python3
"""Final Experiment B evaluation using the frozen independent evaluators."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance


CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
CLASS_IDX = CLASSES.index("Eosinophil")
SIZES = ["big", "small"]
IMAGE_SIZE = 224


def read_split(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["split"] == split and row["qc_decision"] == "keep"]
    if not rows:
        raise ValueError(f"No kept rows for {split}")
    return rows


class RealRows(Dataset):
    def __init__(self, rows, root: Path, transform):
        self.rows, self.root, self.transform = rows, root, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["img_name"]) as image:
            return self.transform(image.convert("RGB")), row["img_name"], row


class GeneratedRows(Dataset):
    def __init__(self, directory: Path, condition: str, transform):
        self.paths = sorted(directory.glob("sample-*.png"))
        self.condition, self.transform = condition, transform
        if len(self.paths) != 926:
            raise ValueError(f"Expected 926 {condition} samples, found {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, path.name, int(path.stem.split("seed-")[-1])


def summarize(labels: list[str], predicted: list[str]) -> dict:
    matrix = [[0, 0], [0, 0]]
    for truth, guess in zip(labels, predicted):
        matrix[SIZES.index(truth)][SIZES.index(guess)] += 1
    per = {}
    for i, value in enumerate(SIZES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_n = sum(row[i] for row in matrix)
        precision = tp / predicted_n if predicted_n else 0.0
        recall = tp / support if support else 0.0
        per[value] = {"support": support, "precision": precision, "recall": recall,
                      "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    total = sum(map(sum, matrix))
    return {"accuracy": sum(matrix[i][i] for i in range(2)) / total,
            "macro_f1": float(np.mean([per[x]["f1"] for x in SIZES])), "values": per,
            "confusion_matrix": {"labels": SIZES, "rows_true_columns_predicted": matrix}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--class-evaluator", type=Path, required=True)
    parser.add_argument("--size-evaluator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest, image_root, sample_root = (p.resolve(strict=True) for p in
                                           (args.manifest, args.image_root, args.sample_root))
    class_path, size_path = args.class_evaluator.resolve(strict=True), args.size_evaluator.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment B final evaluation requires a GPU")
    device = torch.device("cuda")
    torch.set_num_threads(4)

    class_ckpt = torch.load(class_path, map_location=device, weights_only=False)
    if class_ckpt["classes"] != CLASSES:
        raise ValueError("Unexpected class evaluator label order")
    class_model = models.resnet18(weights=None)
    class_model.fc = nn.Linear(class_model.fc.in_features, len(CLASSES))
    class_model.load_state_dict(class_ckpt["state_dict"])
    class_model.to(device).eval()

    size_ckpt = torch.load(size_path, map_location=device, weights_only=False)
    if size_ckpt["classes"] != SIZES or size_ckpt["epoch"] != 17:
        raise ValueError("Unexpected selected cell_size evaluator checkpoint")
    size_model = models.resnet18(weights=None)
    size_model.fc = nn.Linear(size_model.fc.in_features, len(SIZES))
    size_model.load_state_dict(size_ckpt["state_dict"])
    size_model.to(device).eval()

    eval_transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
                                         transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    inception_transform = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])
    all_test = read_split(manifest, "test")
    test_eos = [row for row in all_test if row["label"] == "Eosinophil"]
    train_eos = [row for row in read_split(manifest, "train") if row["label"] == "Eosinophil"]
    val_eos = [row for row in read_split(manifest, "validation") if row["label"] == "Eosinophil"]
    if len(test_eos) != 926:
        raise ValueError(f"Expected frozen test Eosinophil count 926, got {len(test_eos)}")

    real_loader = DataLoader(RealRows(test_eos, image_root, eval_transform), batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)
    real_size_true, real_size_pred = [], []
    for images, _, rows in real_loader:
        with torch.inference_mode():
            probs = size_model(images.to(device)).softmax(1).cpu()
        real_size_true.extend(rows["cell_size"])
        real_size_pred.extend([SIZES[i] for i in probs.argmax(1).tolist()])
    real_size_metrics = summarize(real_size_true, real_size_pred)
    (output / "real_test_size_predictions.json").write_text(json.dumps({
        "count": len(test_eos), "metrics": real_size_metrics,
        "test_used_only_for_final_evaluation": True,
    }, indent=2) + "\n", encoding="utf-8")

    condition_outputs, all_prediction_rows = {}, []
    by_condition: dict[str, list[tuple[int, str, float]]] = {}
    for condition in SIZES:
        generated = GeneratedRows(sample_root / condition, condition, eval_transform)
        loader = DataLoader(generated, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        records = []
        for images, names, seeds in loader:
            with torch.inference_mode():
                class_probs = class_model(images.to(device)).softmax(1).cpu()
                size_probs = size_model(images.to(device)).softmax(1).cpu()
            for name, seed, cp, sp in zip(names, seeds.tolist(), class_probs, size_probs):
                predicted_class = CLASSES[int(cp.argmax())]
                predicted_size = SIZES[int(sp.argmax())]
                records.append({"filename": name, "seed": seed, "condition": condition,
                                "predicted_class": predicted_class,
                                "eosinophil_probability": float(cp[CLASS_IDX]),
                                "predicted_cell_size": predicted_size,
                                "big_probability": float(sp[0]), "small_probability": float(sp[1])})
        with (output / f"{condition}_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        counts = Counter(row["predicted_class"] for row in records)
        target = [row for row in records if row["predicted_cell_size"] == condition]
        condition_outputs[condition] = {
            "count": len(records), "class_prediction_counts": dict(counts),
            "eosinophil_rate": counts["Eosinophil"] / len(records),
            "mean_eosinophil_probability": float(np.mean([r["eosinophil_probability"] for r in records])),
            "target_size_rate": len(target) / len(records),
            "mean_target_size_probability": float(np.mean([r[f"{condition}_probability"] for r in records])),
        }
        by_condition[condition] = [(r["seed"], r["predicted_cell_size"], r["big_probability"]) for r in records]
        all_prediction_rows.extend(records)

    # Pair conditions by seed and compare their predicted size, holding noise fixed.
    paired = []
    pred_map = {(r["condition"], r["seed"]): r for r in all_prediction_rows}
    for seed in range(2026, 2026 + 926):
        big, small = pred_map[("big", seed)], pred_map[("small", seed)]
        paired.append({"seed": seed, "big_prompt_prediction": big["predicted_cell_size"],
                       "small_prompt_prediction": small["predicted_cell_size"],
                       "big_probability_difference": big["big_probability"] - small["big_probability"]})
    with (output / "paired_seed_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)
    pair_effect = {
        "paired_seed_count": len(paired),
        "big_prompt_predicted_big_rate": sum(x["big_prompt_prediction"] == "big" for x in paired) / len(paired),
        "small_prompt_predicted_small_rate": sum(x["small_prompt_prediction"] == "small" for x in paired) / len(paired),
        "mean_big_probability_difference": float(np.mean([x["big_probability_difference"] for x in paired])),
        "both_prompts_different_size_prediction_rate": sum(x["big_prompt_prediction"] != x["small_prompt_prediction"] for x in paired) / len(paired),
    }

    # Distribution comparison uses the predeclared validation mixture, 566 big + 360 small.
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    kid = KernelInceptionDistance(feature=2048, subset_size=900, subsets=50, normalize=True).to(device)
    real_fid_loader = DataLoader(RealRows(test_eos, image_root, inception_transform), batch_size=32,
                                 shuffle=False, num_workers=4)
    for images, _, _ in real_fid_loader:
        fid.update(images.to(device), real=True)
        kid.update(images.to(device), real=True)
    mix_paths = [*(sample_root / "big").glob("sample-*.png")]
    mix_paths = sorted(mix_paths)[:566] + sorted((sample_root / "small").glob("sample-*.png"))[:360]
    if len(mix_paths) != 926:
        raise ValueError(f"Expected 926 samples in fixed FID/KID mixture, got {len(mix_paths)}")
    class GeneratedPathDataset(Dataset):
        def __len__(self): return len(mix_paths)
        def __getitem__(self, index):
            with Image.open(mix_paths[index]) as image:
                return inception_transform(image.convert("RGB"))
    mix_loader = DataLoader(GeneratedPathDataset(), batch_size=32, shuffle=False, num_workers=4)
    for images in mix_loader:
        fid.update(images.to(device), real=False)
        kid.update(images.to(device), real=False)
    fid_value = float(fid.compute().cpu())
    kid_mean, kid_std = kid.compute()

    result = {
        "status": "completed",
        "protocol": {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     "test_split_opened_only_for_final_evaluation": True,
                     "test_eosinophil_count": len(test_eos), "generation_seed_range": [2026, 2951],
                     "paired_initial_noise": True, "class_evaluator": str(class_path),
                     "size_evaluator": str(size_path), "fid_kid_reference": "926 held-out real Eosinophil test images",
                     "fid_kid_generated_mixture": {"big": 566, "small": 360},
                     "fid_kid_extractor": "TorchMetrics torch-fidelity Inception-v3 pool3, 2048 features",
                     "kid_subset_size": 900, "kid_subsets": 50},
        "size_evaluator_real_test_performance": real_size_metrics,
        "generated_by_prompt": condition_outputs,
        "paired_prompt_effect": pair_effect,
        "image_distribution": {"fid": fid_value, "kid_mean": float(kid_mean.cpu()), "kid_std": float(kid_std.cpu())},
        "limitations": ["The size evaluator is imperfect; generated size scores are noisy proxy measurements.",
                        "The dataset's big/small label is relative to nearby RBCs; generated images have no reference labels.",
                        "FID/KID use ImageNet Inception features, which are not microscopy-specific.",
                        "No blinded hematology expert review is included in these computational metrics."],
    }
    (output / "expB_final_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
