"""Local Inference Engine for Historical Sanborn Hazard Detection.

Runs predictions using trained YOLOv11 weights (PyTorch or ONNX) on individual map crops
or batches of images. Draws annotated bounding boxes with confidence scores and exports
structured detection metadata.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("predict")

CLASS_NAMES = {0: "tanque_circular", 1: "rotulo_tanque"}
CLASS_COLORS = {
    0: (0, 0, 220),   # BGR Red for industrial circular tanks
    1: (220, 100, 20), # BGR Blue for hazard text labels
}


class HazardPredictor:
    """Loads trained YOLOv11 model and executes fast CPU/GPU inference."""

    def __init__(
        self,
        weights_path: Union[str, Path] = "models/best.pt",
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: str = "cpu",
    ):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")

        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Ultralytics not installed. Install via: pip install ultralytics")

        logger.info("Loading model weights from: %s (device=%s)", weights_path, device)
        self.model = YOLO(str(weights_path))
        self.conf = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self.weights_path = weights_path

    def predict_image(
        self, image_path: Union[str, Path]
    ) -> Dict[str, Any]:
        """Run detection on a single image file."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found at: {image_path}")

        start_time = time.time()
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        latency_ms = (time.time() - start_time) * 1000.0

        res = results[0]
        orig_img = res.orig_img.copy()

        detections: List[Dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confs, clss):
                x1, y1, x2, y2 = [int(v) for v in box]
                class_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                color = CLASS_COLORS.get(cls_id, (0, 255, 0))

                # Draw bounding box
                cv2.rectangle(orig_img, (x1, y1), (x2, y2), color, 2)

                # Draw label tag with background box
                label_text = f"{class_name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(
                    orig_img,
                    (x1, max(0, y1 - th - 6)),
                    (x1 + tw + 6, max(th + 6, y1)),
                    color,
                    -1,
                )
                cv2.putText(
                    orig_img,
                    label_text,
                    (x1 + 3, max(th + 2, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                detections.append(
                    {
                        "class_id": int(cls_id),
                        "class_name": class_name,
                        "confidence": float(round(conf, 4)),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
                    }
                )

        return {
            "image_path": str(image_path),
            "latency_ms": round(latency_ms, 1),
            "detections_count": len(detections),
            "detections": detections,
            "annotated_image": orig_img,
        }

    def predict_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path] = "data/predictions",
        save_json: bool = True,
    ) -> List[Dict[str, Any]]:
        """Batch inference over all images in a folder."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        images = [p for p in input_dir.iterdir() if p.suffix.lower() in img_exts]
        logger.info("Found %d images in %s for batch inference", len(images), input_dir)

        all_results = []
        for img_p in images:
            out = self.predict_image(img_p)
            out_img_path = output_dir / f"pred_{img_p.name}"
            cv2.imwrite(str(out_img_path), out["annotated_image"])
            out["saved_image"] = str(out_img_path)
            # Remove raw numpy array before storing metadata
            del out["annotated_image"]
            all_results.append(out)

            logger.info(
                "[%s] Found %d assets in %.1f ms",
                img_p.name,
                out["detections_count"],
                out["latency_ms"],
            )

        if save_json:
            json_path = output_dir / "predictions_summary.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2)
            logger.info("Saved batch predictions summary to %s", json_path)

        return all_results


def main():
    parser = argparse.ArgumentParser(description="Local inference engine for historical hazard detection")
    parser.add_argument("--image", type=Path, help="Single image file to predict")
    parser.add_argument("--dir", type=Path, help="Directory of images for batch inference")
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"), help="Path to weights file (best.pt or best.onnx)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image resolution")
    parser.add_argument("--output-dir", type=Path, default=Path("data/predictions"), help="Output directory")
    args = parser.parse_args()

    predictor = HazardPredictor(
        weights_path=args.weights,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
    )

    if args.image:
        res = predictor.predict_image(args.image)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / f"pred_{args.image.name}"
        cv2.imwrite(str(out_path), res["annotated_image"])

        print("\n" + "=" * 60)
        print(f"HAZARD-SCAN INFERENCE REPORT: {args.image.name}")
        print("=" * 60)
        print(f"Inference Latency: {res['latency_ms']} ms")
        print(f"Total Detections: {res['detections_count']}")
        print(f"Annotated Output: {out_path}")
        print("-" * 60)
        for i, det in enumerate(res["detections"], 1):
            print(f"  {i}. {det['class_name'].upper()} - Conf: {det['confidence']*100:.1f}% | Box: {det['bbox_xyxy']}")
        print("=" * 60 + "\n")

    elif args.dir:
        predictor.predict_directory(args.dir, output_dir=args.output_dir)
    else:
        print("Please provide either --image <path> or --dir <folder>")


if __name__ == "__main__":
    main()
