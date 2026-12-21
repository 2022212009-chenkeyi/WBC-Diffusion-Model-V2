#!/usr/bin/env python3
"""Train and evaluate an independent five-class WBC image classifier."""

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


CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IMAGE_SIZE = 224
SEED = 2026
EPOCHS = 30
BATCH_SIZE = 64


def read_split(manifest_path: Path, split: str) -> list[dict[str, str]]:
    rows = []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split or row["qc_decision"] != "keep":
                continue
            if row["label"] not in CLASS_TO_IDX:
                raise ValueError(f"Unexpected WBC label: {row['label']}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No kept rows found for split={split}")
    return rows


class WBCImageDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], image_root: Path, transform):
        self.rows = rows
        self.image_root = image_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.image_root / row["img_name"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, CLASS_TO_IDX[row["label"]]


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth][prediction] += 1
    per_class = {}
    f1_values = []
    for idx, name in enumerate(CLASSES):
        tp = matrix[idx][idx]
        support = sum(matrix[idx])
        predicted = sum(matrix[row][idx] for row in range(len(CLASSES)))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)
    total = sum(sum(row) for row in matrix)
    accuracy = sum(matrix[i][i] for i in range(len(CLASSES))) / total if total else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / len(f1_values),
        "classes": per_class,
        "confusion_matrix": {
            "labels_in_order": CLASSES,
            "rows_true_columns_predicted": matrix,
        },
    }


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    examples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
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
            predictions = logits.argmax(dim=1)
            batch_size = labels.shape[0]
            loss_sum += loss.item() * batch_size
            examples += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
    return loss_sum / examples, compute_metrics(y_true, y_pred)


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
    metadata_path = output_dir / "evaluator_run.json"
    train_rows = read_split(manifest, "train")
    validation_rows = read_split(manifest, "validation")
    train_counts = Counter(row["label"] for row in train_rows)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("The independent class evaluator must run on a GPU node")
    device = torch.device("cuda")

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    train_loader = DataLoader(
        WBCImageDataset(train_rows, image_root, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        WBCImageDataset(validation_rows, image_root, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)
    weights = torch.tensor(
        [sum(train_counts.values()) / (len(CLASSES) * train_counts[name]) for name in CLASSES],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_key = (-1.0, -1.0)
    history_path = output_dir / "training_history.jsonl"
    run_record = {
        "status": "training_and_validation",
        "classes": CLASSES,
        "class_to_index": CLASS_TO_IDX,
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "train_class_counts": dict(train_counts),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "architecture": "ResNet18 trained from random initialization on WBCAtt+ train only",
        "input_size": IMAGE_SIZE,
        "normalization": "RGB to [-1,1]",
        "selection_rule": "highest validation macro-F1, then validation accuracy",
        "test_opened_before_selection": False,
    }
    metadata_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")

    try:
        for epoch in range(1, EPOCHS + 1):
            train_loss, train_metrics = run_epoch(model, train_loader, device, criterion, optimizer)
            validation_loss, validation_metrics = run_epoch(
                model, validation_loader, device, criterion
            )
            scheduler.step()
            row = {
                "epoch": epoch,
                "learning_rate_next": scheduler.get_last_lr()[0],
                "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_macro_f1": validation_metrics["macro_f1"],
            }
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            key = (validation_metrics["macro_f1"], validation_metrics["accuracy"])
            if key > best_key:
                best_key = key
                torch.save(
                    {
                        "state_dict": copy.deepcopy(model.state_dict()),
                        "classes": CLASSES,
                        "class_to_index": CLASS_TO_IDX,
                        "image_size": IMAGE_SIZE,
                        "normalization": "RGB to [-1,1]",
                        "seed": SEED,
                        "epoch": epoch,
                        "validation_loss": validation_loss,
                        "validation_metrics": validation_metrics,
                    },
                    output_dir / "best_classifier.pt",
                )
            print(json.dumps(row), flush=True)

        best = torch.load(output_dir / "best_classifier.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["state_dict"])
        run_record["status"] = "selected_on_validation"
        run_record["selected_epoch"] = best["epoch"]
        run_record["selected_validation_loss"] = best["validation_loss"]
        run_record["selected_validation_metrics"] = best["validation_metrics"]
        run_record["test_opened_before_selection"] = False
        metadata_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")

        # Test rows are intentionally loaded only after the classifier and its
        # selection rule have been fixed by train and validation results.
        test_rows = read_split(manifest, "test")
        test_loader = DataLoader(
            WBCImageDataset(test_rows, image_root, eval_transform),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        test_loss, test_metrics = run_epoch(model, test_loader, device, criterion)
        test_result = {
            "test_count": len(test_rows),
            "test_loss": test_loss,
            "metrics": test_metrics,
            "selected_epoch": best["epoch"],
            "manifest_sha256": run_record["manifest_sha256"],
            "test_used_for_training_or_selection": False,
        }
        (output_dir / "held_out_test_metrics.json").write_text(
            json.dumps(test_result, indent=2) + "\n", encoding="utf-8"
        )
        run_record["status"] = "completed"
        run_record["test_count"] = len(test_rows)
        run_record["held_out_test_metrics_file"] = "held_out_test_metrics.json"
        metadata_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        run_record["status"] = "failed"
        run_record["error"] = f"{type(exc).__name__}: {exc}"
        metadata_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
