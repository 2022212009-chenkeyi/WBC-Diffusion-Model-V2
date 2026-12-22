#!/usr/bin/env python3
"""Train an independent real-image Monocyte vacuole evaluator; keep test closed."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


VALUES = ["no", "yes"]
VALUE_TO_IDX = {value: index for index, value in enumerate(VALUES)}
SEED = 2026
EPOCHS = 30
BATCH_SIZE = 32
IMAGE_SIZE = 224


def load_rows(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["split"] == split and row["qc_decision"] == "keep" and row["label"] == "Monocyte"]
    if not rows or any(row["cytoplasm_vacuole"] not in VALUE_TO_IDX for row in rows):
        raise ValueError(f"Invalid Monocyte Vacuoles rows in {split}")
    return rows


class VacuoleRows(Dataset):
    def __init__(self, rows, image_root: Path, transform):
        self.rows, self.image_root, self.transform = rows, image_root, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / row["img_name"]) as image:
            return self.transform(image.convert("RGB")), VALUE_TO_IDX[row["cytoplasm_vacuole"]]


def summarize(y_true: list[int], y_pred: list[int]) -> dict:
    matrix = [[0, 0], [0, 0]]
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
    per, f1s, recalls = {}, [], []
    for i, value in enumerate(VALUES):
        tp, support = matrix[i][i], sum(matrix[i])
        predicted = sum(matrix[row][i] for row in range(2))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per[value] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
        f1s.append(f1)
        recalls.append(recall)
    total = sum(map(sum, matrix))
    return {"accuracy": sum(matrix[i][i] for i in range(2)) / total,
            "macro_f1": float(np.mean(f1s)), "balanced_accuracy": float(np.mean(recalls)),
            "values": per, "confusion_matrix": {"labels": VALUES, "rows_true_columns_predicted": matrix}}


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, count, truth, probabilities = 0.0, 0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach()) * labels.numel()
            count += labels.numel()
            truth.extend(labels.cpu().tolist())
            probabilities.extend(logits.softmax(1)[:, 1].detach().cpu().tolist())
    return loss_sum / count, truth, probabilities


def choose_threshold(truth: list[int], probs: list[float]) -> tuple[float, dict]:
    candidates = [i / 100 for i in range(10, 91)]
    scored = []
    for threshold in candidates:
        pred = [int(p >= threshold) for p in probs]
        result = summarize(truth, pred)
        scored.append((result["balanced_accuracy"], result["macro_f1"], -abs(threshold - 0.5), threshold, result))
    best = max(scored, key=lambda item: item[:4])
    return best[3], best[4]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest, image_root = args.manifest.resolve(strict=True), args.image_root.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluator output: {output}")
    train_rows, validation_rows = load_rows(manifest, "train"), load_rows(manifest, "validation")
    if len(train_rows) != 828 or len(validation_rows) != 146:
        raise ValueError(f"Unexpected Monocyte counts: train={len(train_rows)}, validation={len(validation_rows)}")
    train_counts = Counter(row["cytoplasm_vacuole"] for row in train_rows)
    validation_counts = Counter(row["cytoplasm_vacuole"] for row in validation_rows)
    if train_counts != {"yes": 388, "no": 440} or validation_counts != {"yes": 62, "no": 84}:
        raise ValueError(f"Unexpected label counts: train={train_counts}, validation={validation_counts}")
    if not torch.cuda.is_available():
        raise RuntimeError("C vacuole evaluator training requires CUDA")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = torch.device("cuda")
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    train_loader = DataLoader(VacuoleRows(train_rows, image_root, train_transform), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True,
                              generator=torch.Generator().manual_seed(SEED))
    validation_loader = DataLoader(VacuoleRows(validation_rows, image_root, eval_transform), batch_size=BATCH_SIZE,
                                   shuffle=False, num_workers=4, pin_memory=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(VALUES))
    model.to(device)
    class_weights = torch.tensor([len(train_rows) / (2 * train_counts[value]) for value in VALUES],
                                 dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    metadata_path, history_path = output / "evaluator_run.json", output / "training_history.jsonl"
    metadata = {"status": "training_validation_only", "architecture": "ResNet18 random initialization",
                "class": "Monocyte", "attribute": "cytoplasm_vacuole", "class_order": VALUES,
                "train_count": len(train_rows), "validation_count": len(validation_rows),
                "train_counts": dict(train_counts), "validation_counts": dict(validation_counts),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "seed": SEED,
                "epochs": EPOCHS, "batch_size": BATCH_SIZE, "input_size": IMAGE_SIZE,
                "selection_rule": "best validation macro-F1, then accuracy; choose probability threshold on validation by balanced accuracy",
                "threshold_candidates": [0.10, 0.90, 0.01], "test_read": False}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    best_key, best_path = (-1.0, -1.0), output / "best_vacuole_classifier.pt"
    try:
        for epoch in range(1, EPOCHS + 1):
            train_loss, train_y, train_p = run_epoch(model, train_loader, device, criterion, optimizer)
            val_loss, val_y, val_p = run_epoch(model, validation_loader, device, criterion)
            threshold, val_metrics = choose_threshold(val_y, val_p)
            scheduler.step()
            row = {"epoch": epoch, "train_loss": train_loss,
                   "train_accuracy_at_0_5": summarize(train_y, [int(p >= 0.5) for p in train_p])["accuracy"],
                   "validation_loss": val_loss, "validation_metrics_at_selected_threshold": val_metrics,
                   "selected_yes_probability_threshold": threshold}
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            key = (val_metrics["macro_f1"], val_metrics["accuracy"])
            if key > best_key:
                best_key = key
                torch.save({"state_dict": copy.deepcopy(model.state_dict()), "classes": VALUES,
                            "positive_class": "yes", "threshold": threshold, "seed": SEED,
                            "epoch": epoch, "validation_loss": val_loss,
                            "validation_metrics": val_metrics}, best_path)
            print(json.dumps(row), flush=True)
        selected = torch.load(best_path, map_location="cpu", weights_only=False)
        metadata.update({"status": "selected_on_validation_test_pending", "selected_epoch": selected["epoch"],
                         "selected_threshold": selected["threshold"],
                         "selected_validation_metrics": selected["validation_metrics"], "test_read": False})
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        metadata.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
