#!/usr/bin/env python3
"""Expose Experiment A images in VS Code without copying them into Git."""

from __future__ import annotations

import argparse
from pathlib import Path


def link_directory(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source:
            return
        target.unlink()
    elif target.exists():
        raise FileExistsError(f"Refusing to replace a non-symlink gallery path: {target}")
    target.symlink_to(source, target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, default=Path("artifacts/expA/generated.md"))
    parser.add_argument(
        "--assets", type=Path, default=Path("artifacts/expA/generated-assets")
    )
    args = parser.parse_args()

    output_root = args.run_dir.resolve(strict=True) / "cytodiff_output"
    model_dir = next(output_root.glob("matek/shot1871_seed0_tpl1/*/Eosinophil"))
    validation_root = model_dir / "validation"
    final_root = model_dir / "final_samples"
    validation_images = sorted(validation_root.glob("epoch-*/*.png"))
    final_images = sorted(final_root.glob("*.png"))
    if len(validation_images) != 40 or len(final_images) != 4:
        raise ValueError(
            f"Expected 40 epoch previews and 4 final samples; found "
            f"{len(validation_images)} and {len(final_images)}"
        )

    gallery = args.gallery.resolve()
    assets = args.assets.resolve()
    link_directory(validation_root, assets / "validation")
    link_directory(final_root, assets / "final_samples")

    lines = [
        "# Experiment A generated images",
        "",
        "These files remain on shared storage. This page links to them; it does not copy them into Git.",
        "",
        f"Training run: Slurm job `{args.run_dir.name}`. Selected checkpoint: epoch 10.",
        "",
        "In VS Code, open this file and choose **Open Preview** (or press `Ctrl+Shift+V`).",
        "",
        "## Final samples from the selected checkpoint",
        "",
    ]
    for image in final_images:
        lines.extend([f"### {image.name}", "", f"![{image.name}](generated-assets/final_samples/{image.name})", ""])

    for epoch in range(10):
        lines.extend([f"## Validation prompt previews — epoch {epoch + 1}", ""])
        for index in range(4):
            name = f"sample-{index:03d}.png"
            lines.extend(
                [
                    f"### Sample {index + 1}",
                    "",
                    f"![Epoch {epoch + 1}, sample {index + 1}](generated-assets/validation/epoch-{epoch}/{name})",
                    "",
                ]
            )

    gallery.parent.mkdir(parents=True, exist_ok=True)
    gallery.write_text("\n".join(lines), encoding="utf-8")
    print(f"Gallery: {gallery}")
    print(f"Assets: {assets} -> shared run directory (not copied)")
    print(f"Images indexed: {len(final_images)} final + {len(validation_images)} epoch previews")


if __name__ == "__main__":
    main()
