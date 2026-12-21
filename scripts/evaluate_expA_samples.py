#!/usr/bin/env python3
"""Final Experiment A evaluation: class fidelity, FID/KID, and train NN screen."""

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
from scipy.fft import dctn
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance


CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IMAGE_SIZE = 224
PROMPT = "peripheral blood smear image; cell_class=Eosinophil"


def read_split(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["split"] == split and row["qc_decision"] == "keep"
        ]
    if not rows:
        raise ValueError(f"No kept rows for split {split}")
    return rows


class ImageRows(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, transform):
        self.rows = rows
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["img_name"]) as image:
            image = self.transform(image.convert("RGB"))
        return image, row["img_name"], row.get("label", "")


class GeneratedImages(Dataset):
    def __init__(self, sample_dir: Path, transform):
        self.paths = sorted(sample_dir.glob("sample-*.png"))
        self.transform = transform
        if not self.paths:
            raise ValueError(f"No generated PNGs found in {sample_dir}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, path.name, "Eosinophil"


def phash(path: Path) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        values = np.asarray(gray, dtype=np.float32)
    low = dctn(values, norm="ortho")[:8, :8]
    values = low.flatten()[1:]
    median = np.median(values)
    bits = values > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = args.manifest.resolve(strict=True)
    image_root = args.image_root.resolve(strict=True)
    sample_dir = args.sample_dir.resolve(strict=True)
    classifier_path = args.classifier.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Final image evaluation requires a GPU")
    device = torch.device("cuda")
    torch.set_num_threads(4)

    checkpoint = torch.load(classifier_path, map_location=device, weights_only=False)
    if checkpoint["classes"] != CLASSES or checkpoint["epoch"] != 23:
        raise ValueError("Unexpected or unapproved evaluator checkpoint")
    classifier = models.resnet18(weights=None)
    classifier.fc = nn.Linear(classifier.fc.in_features, len(CLASSES))
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    to_01 = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
    ])
    # Load the frozen held-out split only now, after the evaluator and generation
    # settings have been fixed. It is used solely for this final evaluation.
    test_rows = read_split(manifest, "test")
    eos_test = [row for row in test_rows if row["label"] == "Eosinophil"]
    train_eos = [row for row in read_split(manifest, "train") if row["label"] == "Eosinophil"]
    generated = GeneratedImages(sample_dir, transform)
    if len(generated) != len(eos_test):
        raise ValueError(f"Expected {len(eos_test)} generated samples to match Eosinophil test count; got {len(generated)}")

    generated_loader = DataLoader(generated, batch_size=args.batch_size, shuffle=False, num_workers=4)
    class_counts: Counter[str] = Counter()
    class_probs: list[float] = []
    generated_hashes: list[tuple[str, int]] = []
    exact_hashes: list[str] = []
    image_records = []
    exact_seen: dict[str, str] = {}
    for images, names, _ in generated_loader:
        with torch.inference_mode():
            probs = classifier(images.to(device)).softmax(dim=1).cpu()
        for name, probability in zip(names, probs):
            predicted = CLASSES[int(probability.argmax())]
            class_counts[predicted] += 1
            class_probs.append(float(probability[CLASS_TO_IDX["Eosinophil"]]))
            image_records.append({"filename": name, **{f"p_{c}": float(probability[i]) for i, c in enumerate(CLASSES)}, "predicted_class": predicted})
            path = sample_dir / name
            generated_hashes.append((name, phash(path)))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            exact_seen[digest] = exact_seen.get(digest, "") or name
            exact_hashes.append(digest)

    with (output_dir / "generated_class_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=image_records[0].keys())
        writer.writeheader()
        writer.writerows(image_records)

    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    kid = KernelInceptionDistance(feature=2048, subset_size=900, subsets=50, normalize=True).to(device)
    real_loader = DataLoader(ImageRows(eos_test, image_root, to_01), batch_size=32, shuffle=False, num_workers=4)
    fake_loader = DataLoader(GeneratedImages(sample_dir, to_01), batch_size=32, shuffle=False, num_workers=4)
    for images, _, _ in real_loader:
        # TorchMetrics normalize=True expects floating RGB in [0, 1].
        batch = images.to(device)
        fid.update(batch, real=True)
        kid.update(batch, real=True)
    for images, _, _ in fake_loader:
        batch = images.to(device)
        fid.update(batch, real=False)
        kid.update(batch, real=False)
    fid_value = float(fid.compute().cpu())
    kid_mean, kid_std = kid.compute()

    train_paths = [image_root / row["img_name"] for row in train_eos]
    train_hashes = [(path.name, phash(path)) for path in train_paths]
    nearest_rows = []
    for generated_name, generated_hash in generated_hashes:
        candidates = [(hamming(generated_hash, real_hash), real_name) for real_name, real_hash in train_hashes]
        distance, nearest_name = min(candidates)
        nearest_rows.append({"generated_filename": generated_name, "nearest_train_filename": nearest_name, "phash_hamming_distance": distance})
    nearest_rows.sort(key=lambda row: (row["phash_hamming_distance"], row["generated_filename"]))
    with (output_dir / "nearest_train_phash.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=nearest_rows[0].keys())
        writer.writeheader()
        writer.writerows(nearest_rows)

    exact_frequencies = Counter(exact_hashes)
    exact_duplicate_pairs = sum(count * (count - 1) // 2 for count in exact_frequencies.values())
    distances = [row["phash_hamming_distance"] for row in nearest_rows]
    result = {
        "status": "completed",
        "protocol": {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "test_split_opened_only_for_final_evaluation": True,
            "test_eosinophil_count": len(eos_test),
            "generated_count": len(generated),
            "seed_start": 2026,
            "prompt": PROMPT,
            "classifier_checkpoint": str(classifier_path),
            "fid_kid_extractor": "TorchMetrics torch-fidelity Inception-v3 pool3, 2048 features",
            "fid_kid_input": "RGB resize 299x299, [0,1] converted to uint8 [0,255]",
            "kid_subset_size": 900,
            "kid_subsets": 50,
            "near_duplicate_method": "64-bit grayscale DCT perceptual hash; generated compared against Eosinophil train images",
        },
        "generated_class_fidelity": {
            "predicted_class_counts": dict(class_counts),
            "eosinophil_target_rate": class_counts["Eosinophil"] / len(generated),
            "mean_eosinophil_probability": float(np.mean(class_probs)),
            "exact_duplicate_generated_pairs": exact_duplicate_pairs,
        },
        "image_distribution": {"fid": fid_value, "kid_mean": float(kid_mean.cpu()), "kid_std": float(kid_std.cpu())},
        "train_nearest_neighbor_screen": {
            "train_eosinophil_count": len(train_eos),
            "phash_hamming_min": int(min(distances)),
            "phash_hamming_median": float(np.median(distances)),
            "phash_hamming_mean": float(np.mean(distances)),
            "phash_hamming_max": int(max(distances)),
            "closest_20_pairs_file": "nearest_train_phash.csv",
        },
        "limitations": [
            "A high evaluator score indicates resemblance to the evaluator's learned class patterns, not biological correctness.",
            "FID/KID use ImageNet Inception features and may not align well with microscopy quality.",
            "Perceptual hashes are a screening tool, not proof of memorization or its absence.",
            "WBCAtt+ has no patient/slide identifiers, so the split is not established as patient-independent.",
        ],
    }
    (output_dir / "expA_final_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
