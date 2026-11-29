"""Automated Pre-Annotation (Weak Supervision) Pipeline for Sanborn Maps.

Combines:
- Baseline 1: Circular Hough Transform + Geometric contour filtering -> 'tanque_circular'
- Baseline 2: RapidOCR text detection + Lexical hazard dictionary -> 'rotulo_tanque'

Exports:
1. YOLO format txt labels (normalized coordinates: class_id xc yc w h)
2. Label Studio pre-annotated JSON tasks (ready for 1-click human verification)
3. Visual preview overlays with color-coded bounding boxes.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("auto_labeler")

CLASS_MAPPING = {
    "tanque_circular": 0,
    "rotulo_tanque": 1,
}

TARGET_KEYWORDS = [
    "OIL",
    "TANK",
    "GASOLINE",
    "GAS",
    "PETROLEUM",
    "NAPHTHA",
    "KEROSENE",
    "BENZINE",
    "WATER",
    "CAP",
    "CAPACITY",
    "BBLS",
    "GALS",
    "STORAGE",
    "STANDPIPE",
    "REFINERY",
    "CRUDE",
    "BOILER",
]


class AutoLabeler:
    def __init__(
        self,
        crops_dir: Path = Path("data/annotations/raw_crops"),
        output_dir: Path = Path("data/annotations/auto_labels"),
    ):
        self.crops_dir = Path(crops_dir)
        self.output_dir = Path(output_dir)
        self.labels_dir = self.output_dir / "labels"
        self.previews_dir = self.output_dir / "previews"
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir.mkdir(parents=True, exist_ok=True)

        self.ocr = RapidOCR()
        logger.info("Initialized AutoLabeler with RapidOCR engine.")

    def detect_tanks_hough(
        self,
        gray: np.ndarray,
        min_radius: int = 18,
        max_radius: int = 220,
    ) -> List[Tuple[float, float, float, float, float]]:
        """Detect distinct circular tanks using strict threshold to eliminate paper hatching."""
        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, (7, 7), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=45,
            param1=65,
            param2=65,  # High threshold for true distinct circular structures
            minRadius=min_radius,
            maxRadius=max_radius,
        )

        boxes = []
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0, :]:
                cx, cy, r = int(c[0]), int(c[1]), int(c[2])

                x1 = max(0, cx - r)
                y1 = max(0, cy - r)
                x2 = min(w, cx + r)
                y2 = min(h, cy + r)
                bw = x2 - x1
                bh = y2 - y1

                if bw < 14 or bh < 14:
                    continue

                xc_norm = (x1 + bw / 2.0) / w
                yc_norm = (y1 + bh / 2.0) / h
                w_norm = bw / w
                h_norm = bh / h
                score = 0.90

                boxes.append((xc_norm, yc_norm, w_norm, h_norm, score))

        return boxes

    def detect_text_labels(
        self,
        img: np.ndarray,
    ) -> List[Tuple[float, float, float, float, float, str]]:
        """Detect hazard text labels. Returns list of (xc, yc, w, h, score, text)."""
        h, w = img.shape[:2]
        ocr_results, _ = self.ocr(img)

        boxes = []
        if ocr_results:
            for box, text, score in ocr_results:
                clean_text = text.strip()
                if not clean_text:
                    continue

                upper = clean_text.upper()
                matched = [kw for kw in TARGET_KEYWORDS if kw in upper]
                if matched:
                    pts = np.array(box)
                    x_min = float(pts[:, 0].min())
                    y_min = float(pts[:, 1].min())
                    x_max = float(pts[:, 0].max())
                    y_max = float(pts[:, 1].max())

                    bw = max(2.0, x_max - x_min)
                    bh = max(2.0, y_max - y_min)

                    xc_norm = (x_min + bw / 2.0) / w
                    yc_norm = (y_min + bh / 2.0) / h
                    w_norm = bw / w
                    h_norm = bh / h

                    boxes.append((xc_norm, yc_norm, w_norm, h_norm, float(score), clean_text))

        return boxes

    def process_crop(
        self,
        crop_path: Path,
        save_preview: bool = True,
    ) -> Dict[str, Any]:
        img = cv2.imread(str(crop_path))
        if img is None:
            return {}

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        tank_boxes = self.detect_tanks_hough(gray)
        text_boxes = self.detect_text_labels(img)

        yolo_lines = []
        label_studio_results = []

        # 1. Format tanks
        for xc, yc, bw, bh, score in tank_boxes:
            yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            # Label Studio uses percentage coordinates (0 to 100)
            label_studio_results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "value": {
                    "rectanglelabels": ["tanque_circular"],
                    "x": (xc - bw / 2.0) * 100.0,
                    "y": (yc - bh / 2.0) * 100.0,
                    "width": bw * 100.0,
                    "height": bh * 100.0,
                },
                "score": score,
            })

        # 2. Format labels
        for xc, yc, bw, bh, score, text_val in text_boxes:
            yolo_lines.append(f"1 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            label_studio_results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "value": {
                    "rectanglelabels": ["rotulo_tanque"],
                    "x": (xc - bw / 2.0) * 100.0,
                    "y": (yc - bh / 2.0) * 100.0,
                    "width": bw * 100.0,
                    "height": bh * 100.0,
                },
                "score": score,
            })

        # Write YOLO txt
        txt_path = self.labels_dir / f"{crop_path.stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

        # Draw Preview Overlay
        if save_preview and (tank_boxes or text_boxes):
            preview = img.copy()
            for xc, yc, bw, bh, score in tank_boxes:
                x1 = int((xc - bw / 2.0) * w)
                y1 = int((yc - bh / 2.0) * h)
                x2 = int((xc + bw / 2.0) * w)
                y2 = int((yc + bh / 2.0) * h)
                cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 230, 0), 2)
                cv2.putText(
                    preview, "tanque_circular", (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1
                )

            for xc, yc, bw, bh, score, text_val in text_boxes:
                x1 = int((xc - bw / 2.0) * w)
                y1 = int((yc - bh / 2.0) * h)
                x2 = int((xc + bw / 2.0) * w)
                y2 = int((yc + bh / 2.0) * h)
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    preview, f"rotulo: {text_val}", (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1
                )

            cv2.imwrite(str(self.previews_dir / f"{crop_path.stem}_preview.jpg"), preview)

        return {
            "crop_id": crop_path.stem,
            "filename": crop_path.name,
            "tanks_count": len(tank_boxes),
            "labels_count": len(text_boxes),
            "label_studio_task": {
                "data": {"image": f"/data/local-files/?d=annotations/raw_crops/{crop_path.name}"},
                "predictions": [
                    {
                        "model_version": "baseline_weak_supervision_v1",
                        "score": 0.85,
                        "result": label_studio_results,
                    }
                ] if label_studio_results else [],
            },
        }

    def run_all(self) -> Dict[str, Any]:
        crop_files = sorted(self.crops_dir.glob("*.jpg"))
        logger.info("Running auto-labeling on %d crops...", len(crop_files))

        total_tanks = 0
        total_labels = 0
        label_studio_tasks = []
        crop_summaries = []

        for idx, cp in enumerate(crop_files):
            res = self.process_crop(cp)
            if not res:
                continue

            total_tanks += res["tanks_count"]
            total_labels += res["labels_count"]
            label_studio_tasks.append(res["label_studio_task"])
            crop_summaries.append({
                "crop_id": res["crop_id"],
                "tanks": res["tanks_count"],
                "labels": res["labels_count"],
            })

            if (idx + 1) % 25 == 0 or (idx + 1) == len(crop_files):
                logger.info("[%d/%d] Processed %s...", idx + 1, len(crop_files), cp.name)

        # Export Label Studio Tasks JSON
        ls_export_path = self.output_dir / "label_studio_preannotations.json"
        with open(ls_export_path, "w", encoding="utf-8") as f:
            json.dump(label_studio_tasks, f, indent=2)

        summary = {
            "total_crops_processed": len(crop_files),
            "total_tanks_prelabeled": total_tanks,
            "total_hazard_labels_prelabeled": total_labels,
            "crops_with_detections": len([c for c in crop_summaries if c["tanks"] > 0 or c["labels"] > 0]),
            "label_studio_json": str(ls_export_path),
        }

        # Save summary JSON
        with open(self.output_dir / "auto_labeling_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Pre-annotation complete!")
        logger.info("Prelabeled tanks: %d | Prelabeled hazard labels: %d", total_tanks, total_labels)
        return summary


if __name__ == "__main__":
    labeler = AutoLabeler()
    summary = labeler.run_all()
    print("\n" + "=" * 60)
    print("AUTO-LABELING COMPLETE")
    print(f"Crops Processed: {summary['total_crops_processed']}")
    print(f"Tanks Prelabeled: {summary['total_tanks_prelabeled']}")
    print(f"Hazard Labels Prelabeled: {summary['total_hazard_labels_prelabeled']}")
    print(f"Crops with Annotations: {summary['crops_with_detections']}")
    print(f"Label Studio Task File: {summary['label_studio_json']}")
    print("=" * 60)
