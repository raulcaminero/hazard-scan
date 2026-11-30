"""YOLOv11 Fine-Tuning Pipeline for Historical Sanborn Hazard Detection.

Trains Baseline 3 on the partitioned dataset:
- Fine-tunes pre-trained YOLOv11 (nano or small)
- Data augmentations tuned for historical maps (rotation, paper degradation jitter, mosaic)
- Exports trained model to ONNX for production inference in Python or Go.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_yolo")


def train_yolo(
    data_yaml: Path = Path("data/dataset/dataset.yaml"),
    model_name: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "",
    project_dir: Path = Path("models/yolo_runs"),
    name: str = "sanborn_yolo11",
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error(
            "Ultralytics is not installed. Install with: pip install ultralytics"
        )
        raise

    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found at: {data_yaml}")

    logger.info("Initializing YOLO model: %s", model_name)
    model = YOLO(model_name)

    logger.info(
        "Starting training for %d epochs (imgsz=%d, batch=%d) on %s",
        epochs, imgsz, batch_size, data_yaml
    )

    import torch

    # Device auto-detection
    if device in ["0", "cuda", "gpu"] and not torch.cuda.is_available():
        logger.warning(
            "CUDA device=%s requested, but CUDA is not available. Falling back to CPU.",
            device,
        )
        device = "cpu"
    elif not device or device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    logger.info("Using device: %s (CUDA available: %s)", device, torch.cuda.is_available())

    # Train with augmentations calibrated for historical map sheets
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        # Augmentations
        degrees=20.0,       # Historical maps can have text and tanks at various orientations
        fliplr=0.5,         # Horizontal flips
        flipud=0.5,         # Vertical flips (maps have no fixed gravity)
        hsv_h=0.015,
        hsv_s=0.4,          # Simulates aged paper and stains
        hsv_v=0.4,          # Simulates fading and lighting variations
        mosaic=1.0,         # Mosaic stitching
        close_mosaic=10,
        patience=15,        # Early stopping patience
        save=True,
        plots=True,
    )

    # Export best weights to ONNX format
    best_weights = Path(project_dir) / name / "weights" / "best.pt"
    if best_weights.exists():
        logger.info("Found best checkpoint at %s. Exporting to ONNX...", best_weights)
        best_model = YOLO(str(best_weights))
        onnx_path = best_model.export(format="onnx", dynamic=True)
        logger.info("ONNX model exported to: %s", onnx_path)

    # Run evaluation on test split
    logger.info("Evaluating best model on test partition...")
    test_metrics = model.val(data=str(data_yaml), split="test")
    logger.info("Test results: %s", test_metrics)

    return best_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 on Sanborn dataset")
    parser.add_argument("--data", type=Path, default=Path("data/dataset/dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Pretrained model (yolo11n.pt, yolo11s.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="", help="Device: '0', 'cpu', etc.")
    args = parser.parse_args()

    train_yolo(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        device=args.device,
    )
