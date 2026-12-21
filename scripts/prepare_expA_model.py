#!/usr/bin/env python3
"""Resolve and cache the exact SD 2.1 base snapshot used by Experiment A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


REPO_ID = "sd2-community/stable-diffusion-2-1-base"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--pin-file", type=Path, required=True)
    args = parser.parse_args()

    info = HfApi().model_info(REPO_ID, revision="main")
    snapshot_path = Path(
        snapshot_download(
            repo_id=REPO_ID,
            revision=info.sha,
            cache_dir=args.cache_root.resolve(),
        )
    ).resolve(strict=True)
    if not (snapshot_path / "model_index.json").is_file():
        raise RuntimeError(f"Downloaded snapshot is missing model_index.json: {snapshot_path}")

    args.pin_file.parent.mkdir(parents=True, exist_ok=True)
    pin = {
        "repo_id": REPO_ID,
        "revision": info.sha,
        "snapshot_path": str(snapshot_path),
        "license": getattr(info.card_data, "license", None),
        "model_card_url": f"https://huggingface.co/{REPO_ID}",
    }
    args.pin_file.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pin, indent=2))


if __name__ == "__main__":
    main()
