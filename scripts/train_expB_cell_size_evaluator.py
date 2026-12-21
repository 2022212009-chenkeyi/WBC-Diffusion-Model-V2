#!/usr/bin/env python3
"""Train a real-data Eosinophil cell_size evaluator; do not read held-out test."""

from __future__ import annotations

import copy
import argparse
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


VALUES = ["big", "small"]
VALUE_TO_IDX = {name: index for index, name in enumerate(VALUES)}
CLASS = "Eosinophil"
IMAGE_SIZE = 224
SEED = 2026
EPOCHS = 30
BATCH_SIZE = 64


def read_split(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["split"] == split
            and row["qc_decision"] == "keep"
            and row["label"] == CLASS
        ]
    if not rows or any(row["cell_size"] not in VALUE_TO_IDX for row in rows):
        raise ValueError(f"Invalid {split} Eosinophil cell_size rows")
    return rows


class CellSizeDataset(Dataset):
    def __init__(self, rows, image_root: Path, transform):
        self.rows = rows
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / row["img_name"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, VALUE_TO_IDX[row["cell_size"]]


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    matrix = [[0, 0], [0, 0]]
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth][prediction] += 1
    per_value = {}
    f1s = []
    for index, value in enumerate(VALUES):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(2))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_value[value] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        f1s.append(f1)
    total = sum(sum(row) for row in matrix)
    return {
        "accuracy": sum(matrix[i][i] for i in range(2)) / total,
        "macro_f1": sum(f1s) / 2,
        "values": per_value,
        "confusion_matrix": {"labels_in_order": VALUES, "rows_true_columns_predicted": matrix},
    }


def run(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, count, y_true, y_pred = 0.0, 0, [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(1)
            batch_count = labels.shape[0]
            losses += loss.item() * batch_count
            count += batch_count
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
    return losses / count, metrics(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    image_root = args.image_root.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows, validation_rows = read_split(manifest, "train"), read_split(manifest, "validation")
    counts = Counter(row["cell_size"] for row in train_rows)
    if len(train_rows) != 1871 or len(validation_rows) != 314:
        raise ValueError(f"Unexpected Eosinophil counts: train={len(train_rows)}, validation={len(validation_rows)}")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("The independent cell_size evaluator requires a GPU")
    device = torch.device("cuda")

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_loader = DataLoader(CellSizeDataset(train_rows, image_root, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, generator=torch.Generator().manual_seed(SEED))
    validation_loader = DataLoader(CellSizeDataset(validation_rows, image_root, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(VALUES))
    model.to(device)
    weights = torch.tensor([len(train_rows) / (2 * counts[value]) for value in VALUES], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history_path = output_dir / "training_history.jsonl"
    metadata_path = output_dir / "evaluator_run.json"
    metadata = {
        "status": "training_and_validation",
        "architecture": "ResNet18 initialized from random weights",
        "class_filter": CLASS,
        "attribute": "cell_size",
        "values": VALUES,
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "train_value_counts": dict(counts),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "input_size": IMAGE_SIZE,
        "normalization": "RGB to [-1,1]",
        "selection_rule": "highest validation macro-F1, then validation accuracy",
        "test_read": False,
        "limitation": "cell_size is relative to neighboring RBC size; crop scale/context may be learned as a shortcut",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    best_key = (-1.0, -1.0)
    try:
        for epoch in range(1, EPOCHS + 1):
            train_loss, train_metrics = run(model, train_loader, device, criterion, optimizer)
            validation_loss, validation_metrics = run(model, validation_loader, device, criterion)
            scheduler.step()
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_macro_f1": validation_metrics["macro_f1"],
            }
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            key = (validation_metrics["macro_f1"], validation_metrics["accuracy"])
            if key > best_key:
                best_key = key
                torch.save({
                    "state_dict": copy.deepcopy(model.state_dict()),
                    "classes": VALUES,
                    "class_to_index": VALUE_TO_IDX,
                    "class_filter": CLASS,
                    "attribute": "cell_size",
                    "image_size": IMAGE_SIZE,
                    "normalization": "RGB to [-1,1]",
                    "seed": SEED,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "validation_metrics": validation_metrics,
                }, output_dir / "best_cell_size_classifier.pt")
            print(json.dumps(record), flush=True)
        best = torch.load(output_dir / "best_cell_size_classifier.pt", map_location=device, weights_only=False)
        metadata.update({
            "status": "selected_on_validation_test_pending",
            "selected_epoch": best["epoch"],
            "selected_validation_loss": best["validation_loss"],
            "selected_validation_metrics": best["validation_metrics"],
            "test_read": False,
        })
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
