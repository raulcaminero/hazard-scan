"""Partitions pre-annotated crops and YOLO labels into train, val, and test splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import random
import shutil
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("split_dataset")


def partition_dataset(
    images_dir: Path = Path("data/annotations/raw_crops"),
    labels_dir: Path = Path("data/annotations/auto_labels/labels"),
    output_dir: Path = Path("data/dataset"),
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, int]:
    """Split dataset into train, val, and test partitions following standard ML protocol."""
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"
    random.seed(seed)

    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    logger.info("Found %d total image crops in %s", len(image_files), images_dir)

    # If dataset already partitioned and raw_crops empty, preserve existing partition
    existing_train_imgs = list((output_dir / "images" / "train").glob("*.jpg"))
    if len(image_files) == 0 and len(existing_train_imgs) > 0:
        counts = {
            "train": len(list((output_dir / "images" / "train").glob("*.jpg"))),
            "val": len(list((output_dir / "images" / "val").glob("*.jpg"))),
            "test": len(list((output_dir / "images" / "test").glob("*.jpg"))),
        }
        logger.info("Dataset already partitioned and present in %s: %s", output_dir, counts)
        # Ensure yaml exists
        yaml_content = f"""# Hazard-Scan (Proyecto Sanborn) Dataset Configuration
path: {output_dir.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: tanque_circular
  1: rotulo_tanque
"""
        yaml_path = output_dir / "dataset.yaml"
        yaml_path.write_text(yaml_content, encoding="utf-8")
        return counts

    # Group crops by parent sheet to avoid data leakage across splits
    sheets: Dict[str, List[Path]] = {}
    for img_p in image_files:
        # Extract parent sheet id (e.g. '1891-002' from '1891-002_t0001.jpg')
        sheet_id = img_p.stem.split("_t")[0]
        sheets.setdefault(sheet_id, []).append(img_p)

    sheet_keys = sorted(list(sheets.keys()))
    random.shuffle(sheet_keys)

    n_sheets = len(sheet_keys)
    n_train = max(1, int(n_sheets * train_ratio))
    n_val = max(1, int(n_sheets * val_ratio))

    train_sheets = set(sheet_keys[:n_train])
    val_sheets = set(sheet_keys[n_train : n_train + n_val])
    test_sheets = set(sheet_keys[n_train + n_val :])

    logger.info(
        "Partitioned %d sheets: Train=%d sheets, Val=%d sheets, Test=%d sheets",
        n_sheets, len(train_sheets), len(val_sheets), len(test_sheets)
    )

    counts = {"train": 0, "val": 0, "test": 0}

    for sheet_id, crops in sheets.items():
        if sheet_id in train_sheets:
            split = "train"
        elif sheet_id in val_sheets:
            split = "val"
        else:
            split = "test"

        for img_p in crops:
            lbl_p = labels_dir / f"{img_p.stem}.txt"

            # Copy image
            shutil.copy2(img_p, output_dir / "images" / split / img_p.name)

            # Copy or create empty label file
            dest_lbl = output_dir / "labels" / split / f"{img_p.stem}.txt"
            if lbl_p.exists():
                shutil.copy2(lbl_p, dest_lbl)
            else:
                dest_lbl.touch()

            counts[split] += 1

    logger.info("Dataset partition complete: %s", counts)

    # Generate YOLO dataset YAML
    yaml_content = f"""# Hazard-Scan (Proyecto Sanborn) Dataset Configuration
path: {output_dir.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: tanque_circular
  1: rotulo_tanque
"""
    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    logger.info("Generated YOLO dataset config at %s", yaml_path)

    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Partition dataset into train/val/test splits")
    parser.add_argument("--images-dir", type=Path, default=Path("data/annotations/raw_crops"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/annotations/auto_labels/labels"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/dataset"))
    args = parser.parse_args()

    partition_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
    )
