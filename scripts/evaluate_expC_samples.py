#!/usr/bin/env python3
"""Final C evaluation of class fidelity, vacuole prompting, paired effects, and FID/KID."""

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
VACUOLE_VALUES = ["no", "yes"]
IMAGE_SIZE = 224


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["split"] == split and row["qc_decision"] == "keep"]
    if not rows:
        raise ValueError(f"No kept rows found for {split}")
    return rows


class RealRows(Dataset):
    def __init__(self, rows, image_root: Path, transform):
        self.rows, self.image_root, self.transform = rows, image_root, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / row["img_name"]) as image:
            return self.transform(image.convert("RGB")), row


class GeneratedRows(Dataset):
    def __init__(self, root: Path, variant: str, condition: str, transform):
        self.directory = root / variant.lower() / condition
        self.paths = sorted(self.directory.glob("sample-*.png"))
        self.variant, self.condition, self.transform = variant, condition, transform
        self.manifest_path = self.directory / "sample_manifest.csv"
        if len(self.paths) != 926 or not self.manifest_path.is_file():
            raise ValueError(f"Expected 926 images and manifest at {self.directory}, got {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        seed = int(path.stem.rsplit("seed-", 1)[1])
        return tensor, path.name, seed


def binary_metrics(truth: list[str], predicted: list[str]) -> dict:
    matrix = [[0, 0], [0, 0]]
    for actual, guess in zip(truth, predicted):
        matrix[VACUOLE_VALUES.index(actual)][VACUOLE_VALUES.index(guess)] += 1
    per, f1s, recalls = {}, [], []
    for i, value in enumerate(VACUOLE_VALUES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_n = sum(matrix[row][i] for row in range(2))
        precision = tp / predicted_n if predicted_n else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per[value] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
        f1s.append(f1)
        recalls.append(recall)
    total = sum(map(sum, matrix))
    return {"accuracy": sum(matrix[i][i] for i in range(2)) / total,
            "macro_f1": float(np.mean(f1s)), "balanced_accuracy": float(np.mean(recalls)),
            "values": per, "confusion_matrix": {"labels": VACUOLE_VALUES, "rows_true_columns_predicted": matrix}}


def load_resnet(path: Path, classes: list[str], device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("classes") != classes:
        raise ValueError(f"Unexpected classes in evaluator {path}: {checkpoint.get('classes')}")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def verify_generations(root: Path, variant: str, sample_count: int = 926) -> dict[str, Path]:
    meta_path = root / variant.lower() / "generation_run.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or metadata.get("generated_count_per_condition") != sample_count:
        raise ValueError(f"Generation incomplete for {variant}: {metadata}")
    result = {}
    expected_seeds = list(range(2026, 2026 + sample_count))
    for condition in ("yes", "no"):
        manifest = root / variant.lower() / condition / "sample_manifest.csv"
        with manifest.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        seeds = [int(row["seed"]) for row in rows]
        if len(rows) != sample_count or seeds != expected_seeds:
            raise ValueError(f"Bad {variant}-{condition} generation manifest: {len(rows)} rows")
        result[condition] = manifest
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--c1-root", type=Path, required=True)
    parser.add_argument("--c2-root", type=Path, required=True)
    parser.add_argument("--class-evaluator", type=Path, required=True)
    parser.add_argument("--vacuole-evaluator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest, image_root, c1_root, c2_root = [p.resolve(strict=True) for p in
                                               (args.manifest, args.image_root, args.c1_root, args.c2_root)]
    class_path, vac_path = args.class_evaluator.resolve(strict=True), args.vacuole_evaluator.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment C final evaluation requires CUDA")
    generated_roots = {"C1": c1_root, "C2": c2_root}
    generation_manifests = {variant: verify_generations(root, variant) for variant, root in generated_roots.items()}
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_num_threads(4)
    class_model, class_ckpt = load_resnet(class_path, CLASSES, device)
    vac_model, vac_ckpt = load_resnet(vac_path, VACUOLE_VALUES, device)
    threshold = float(vac_ckpt["threshold"])

    classify_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    inception_transform = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])

    # Test is opened only here, after both generators and evaluator checkpoint are frozen.
    test_rows = [row for row in read_rows(manifest, "test") if row["label"] == "Monocyte"]
    expected_counts = Counter(row["cytoplasm_vacuole"] for row in test_rows)
    if len(test_rows) != 445 or expected_counts != {"yes": 203, "no": 242}:
        raise ValueError(f"Unexpected final Monocyte test split: {len(test_rows)} / {expected_counts}")
    real_loader = DataLoader(RealRows(test_rows, image_root, classify_transform), batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)
    real_class_preds, real_vac_truth, real_vac_preds, real_vac_yes_probs = [], [], [], []
    for images, rows in real_loader:
        with torch.inference_mode():
            class_probs = class_model(images.to(device)).softmax(1).cpu()
            vac_probs = vac_model(images.to(device)).softmax(1).cpu()
        real_class_preds.extend([CLASSES[i] for i in class_probs.argmax(1).tolist()])
        real_vac_truth.extend(rows["cytoplasm_vacuole"])
        real_vac_yes_probs.extend(vac_probs[:, VACUOLE_VALUES.index("yes")].tolist())
        real_vac_preds.extend(["yes" if p >= threshold else "no" for p in vac_probs[:, 1].tolist()])
    real_class_correct = sum(name == "Monocyte" for name in real_class_preds)
    real_vac_metrics = binary_metrics(real_vac_truth, real_vac_preds)

    real_inception_loader = DataLoader(RealRows(test_rows, image_root, inception_transform), batch_size=32,
                                       shuffle=False, num_workers=4)
    real_inception = [images for images, _ in real_inception_loader]
    real_inception = torch.cat(real_inception)
    generated_summary, all_predictions = {}, {}
    distribution_metrics = {}
    for variant, root in generated_roots.items():
        per_condition = {}
        for condition in ("yes", "no"):
            dataset = GeneratedRows(root, variant, condition, classify_transform)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
            records = []
            for images, names, seeds in loader:
                with torch.inference_mode():
                    class_probs = class_model(images.to(device)).softmax(1).cpu()
                    vac_probs = vac_model(images.to(device)).softmax(1).cpu()
                for name, seed, cp, vp in zip(names, seeds.tolist(), class_probs, vac_probs):
                    yes_prob = float(vp[VACUOLE_VALUES.index("yes")])
                    records.append({"filename": name, "seed": seed, "variant": variant, "prompt_condition": condition,
                                    "predicted_class": CLASSES[int(cp.argmax())],
                                    "monocyte_probability": float(cp[CLASSES.index("Monocyte")]),
                                    "predicted_vacuole": "yes" if yes_prob >= threshold else "no",
                                    "yes_probability": yes_prob, "vacuole_threshold": threshold,
                                    "vacuole_confidence": max(yes_prob, 1.0 - yes_prob)})
            condition_dir = output / f"{variant.lower()}_{condition}"
            condition_dir.mkdir()
            with (condition_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            class_counts = Counter(row["predicted_class"] for row in records)
            predicted_yes = sum(row["predicted_vacuole"] == "yes" for row in records)
            per_condition[condition] = {
                "count": len(records), "class_prediction_counts": dict(class_counts),
                "monocyte_rate": class_counts["Monocyte"] / len(records),
                "mean_monocyte_probability": float(np.mean([row["monocyte_probability"] for row in records])),
                "vacuole_yes_rate": predicted_yes / len(records),
                "mean_yes_probability": float(np.mean([row["yes_probability"] for row in records])),
                "low_confidence_count_below_0_65": sum(row["vacuole_confidence"] < 0.65 for row in records),
            }
            all_predictions[(variant, condition)] = {row["seed"]: row for row in records}

            fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
            kid = KernelInceptionDistance(feature=2048, subset_size=400, subsets=50, normalize=True).to(device)
            for start in range(0, len(real_inception), 32):
                fid.update(real_inception[start:start + 32].to(device), real=True)
                kid.update(real_inception[start:start + 32].to(device), real=True)
            inception_dataset = GeneratedRows(root, variant, condition, inception_transform)
            inception_loader = DataLoader(inception_dataset, batch_size=32, shuffle=False, num_workers=4)
            for images, _, _ in inception_loader:
                fid.update(images.to(device), real=False)
                kid.update(images.to(device), real=False)
            torch.manual_seed(2026)
            fid_value = float(fid.compute().cpu())
            kid_mean, kid_std = kid.compute()
            distribution_metrics[f"{variant}-{condition.upper()}"] = {
                "fid": fid_value, "kid_mean": float(kid_mean.cpu()), "kid_std": float(kid_std.cpu()),
                "real_reference_count": len(test_rows), "generated_count": len(records),
                "kid_subset_size": 400, "kid_subsets": 50,
            }
        generated_summary[variant] = per_condition

    paired_summary = {}
    for variant in ("C1", "C2"):
        yes_map, no_map = all_predictions[(variant, "yes")], all_predictions[(variant, "no")]
        seeds = sorted(set(yes_map) & set(no_map))
        differences = [yes_map[seed]["yes_probability"] - no_map[seed]["yes_probability"] for seed in seeds]
        switched = [yes_map[seed]["predicted_vacuole"] != no_map[seed]["predicted_vacuole"] for seed in seeds]
        paired_summary[variant] = {"paired_seed_count": len(seeds),
                                   "p_yes_rate_under_yes_prompt": generated_summary[variant]["yes"]["vacuole_yes_rate"],
                                   "p_yes_rate_under_no_prompt": generated_summary[variant]["no"]["vacuole_yes_rate"],
                                   "delta_p_yes": generated_summary[variant]["yes"]["vacuole_yes_rate"] - generated_summary[variant]["no"]["vacuole_yes_rate"],
                                   "mean_p_yes_probability_difference": float(np.mean(differences)),
                                   "paired_prediction_switch_rate": float(np.mean(switched))}

    result = {
        "status": "completed", "experiment_id": "WBC-CYTO-C-001",
        "protocol": {"manifest_sha256": sha256(manifest), "test_split_opened_only_after_training_generation_and_evaluator_selection": True,
                     "real_monocyte_test_count": len(test_rows), "real_test_vacuole_counts": dict(expected_counts),
                     "class_evaluator": str(class_path), "class_evaluator_epoch": class_ckpt.get("epoch"),
                     "vacuole_evaluator": str(vac_path), "vacuole_evaluator_epoch": vac_ckpt.get("epoch"),
                     "vacuole_threshold_selected_on_validation": threshold,
                     "generation_seed_range": [2026, 2951], "paired_initial_noise": True,
                     "fid_kid_extractor": "TorchMetrics torch-fidelity Inception-v3 pool3, 2048 features",
                     "kid_subset_size": 400, "kid_subsets": 50},
        "real_monocyte_test": {"count": len(test_rows),
                               "class_accuracy": real_class_correct / len(test_rows),
                               "vacuole_classifier_metrics": real_vac_metrics},
        "generated_by_condition": generated_summary,
        "paired_prompt_effect": paired_summary,
        "image_distribution": distribution_metrics,
        "limitations": ["Classifier predictions are not hematology-expert confirmation.",
                        "FID/KID use ImageNet Inception features and are secondary distribution measures.",
                        "No reliable generated-image segmentation ground truth is available.",
                        "No blinded hematology expert review is included in these computational scores."]}
    (output / "expC_final_evaluation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
