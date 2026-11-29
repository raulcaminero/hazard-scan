"""Fase 0 Spike: Readability and Geometry Detection on Sanborn Maps.

Tests:
1. Circular Hough Transform to isolate tank geometries.
2. OCR (RapidOCR ONNX + optional Tesseract) on Regions of Interest (ROI) for industrial labels:
   'OIL TANK', 'GASOLINE', 'WATER TANK', 'CAP', etc.
3. Resolution comparison (Standard vs IIIF High-Res).
"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
    RAPIDOCR_AVAILABLE = True
except ImportError:
    RAPIDOCR_AVAILABLE = False

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fase0_spike")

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
    "BBLS",
    "GALS",
    "STORAGE",
    "STANDPIPE",
    "REFINERY",
    "CRUDE",
]


class SanbornFase0Spike:
    """Spike runner for testing Hough circles and OCR readability on historical Sanborn maps."""

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        output_dir: Path = Path("data/spike_results"),
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir = self.output_dir / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.rapid_ocr = None
        if RAPIDOCR_AVAILABLE:
            try:
                self.rapid_ocr = RapidOCR()
                logger.info("RapidOCR (ONNX engine) initialized successfully.")
            except Exception as e:
                logger.warning("Could not initialize RapidOCR: %s", e)

        self.use_tesseract = False
        if PYTESSERACT_AVAILABLE:
            if tesseract_cmd and Path(tesseract_cmd).exists():
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
                self.use_tesseract = True
            else:
                # Check default command
                try:
                    pytesseract.get_tesseract_version()
                    self.use_tesseract = True
                except Exception:
                    self.use_tesseract = False

    def detect_circles(
        self,
        image_gray: np.ndarray,
        dp: float = 1.2,
        min_dist: float = 35.0,
        param1: float = 50.0,
        param2: float = 32.0,
        min_radius: int = 12,
        max_radius: int = 280,
    ) -> List[Tuple[int, int, int]]:
        """Run Circular Hough Transform to find candidate circular storage tanks."""
        blurred = cv2.GaussianBlur(image_gray, (7, 7), 1.5)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )

        detected = []
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                detected.append((int(i[0]), int(i[1]), int(i[2])))
        return detected

    def run_ocr(self, roi: np.ndarray) -> Dict[str, Any]:
        """Perform OCR on ROI using RapidOCR (and Tesseract if available) with keyword matching."""
        all_texts = []
        confidences = []
        matched_keywords = set()

        # 1. Primary: RapidOCR (handles angled, curved and degraded text)
        if self.rapid_ocr is not None:
            try:
                ocr_results, _ = self.rapid_ocr(roi)
                if ocr_results:
                    for line_box, text, score in ocr_results:
                        clean_text = text.strip()
                        if clean_text:
                            all_texts.append(clean_text)
                            confidences.append(float(score))
                            upper_t = clean_text.upper()
                            for kw in TARGET_KEYWORDS:
                                if kw in upper_t:
                                    matched_keywords.add(kw)
            except Exception as e:
                logger.debug("RapidOCR execution error: %s", e)

        # 2. Secondary: Tesseract (if configured)
        if self.use_tesseract:
            try:
                tess_text = pytesseract.image_to_string(roi, config="--psm 11")
                for line in tess_text.splitlines():
                    clean_l = line.strip()
                    if clean_l:
                        all_texts.append(clean_l)
                        upper_l = clean_l.upper()
                        for kw in TARGET_KEYWORDS:
                            if kw in upper_l:
                                matched_keywords.add(kw)
            except Exception as e:
                logger.debug("Tesseract execution error: %s", e)

        full_text = " | ".join(all_texts)
        avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0

        return {
            "text": full_text,
            "matches": sorted(list(matched_keywords)),
            "confidence": avg_confidence,
            "has_hazard_keyword": len(matched_keywords) > 0,
        }

    def process_sheet(
        self,
        image_path: Path,
        sheet_id: str,
        save_overlay: bool = True,
    ) -> Dict[str, Any]:
        """Process a single Sanborn map sheet: detects circles, extracts crops, runs OCR."""
        start_time = time.time()
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        circles = self.detect_circles(gray)
        logger.info("Sheet %s (%dx%d): detected %d circles", sheet_id, w, h, len(circles))

        candidates = []
        annotated = img.copy() if save_overlay else None

        for idx, (cx, cy, r) in enumerate(circles):
            # Extract ROI with 40% margin around the circle
            margin = int(r * 0.40)
            x1 = max(0, cx - r - margin)
            y1 = max(0, cy - r - margin)
            x2 = min(w, cx + r + margin)
            y2 = min(h, cy + r + margin)

            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # Run OCR
            ocr_res = self.run_ocr(roi)

            # Save crop
            crop_filename = f"{sheet_id}_c{idx:03d}_r{r}.png"
            crop_path = self.crops_dir / crop_filename
            cv2.imwrite(str(crop_path), roi)

            candidate = {
                "id": f"{sheet_id}_{idx:03d}",
                "center": (cx, cy),
                "radius": r,
                "bbox": [x1, y1, x2, y2],
                "crop_path": str(crop_path),
                "ocr": ocr_res,
            }
            candidates.append(candidate)

            # Visual overlay
            if annotated is not None:
                color = (0, 230, 0) if ocr_res["has_hazard_keyword"] else (240, 140, 0)
                thickness = 3 if ocr_res["has_hazard_keyword"] else 2
                cv2.circle(annotated, (cx, cy), r, color, thickness)
                cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)

                if ocr_res["has_hazard_keyword"]:
                    label_str = ",".join(ocr_res["matches"])
                    cv2.putText(
                        annotated,
                        label_str,
                        (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

        if annotated is not None:
            overlay_path = self.output_dir / f"{sheet_id}_annotated.jpg"
            cv2.imwrite(str(overlay_path), annotated)

        elapsed = time.time() - start_time
        keyword_hits = [c for c in candidates if c["ocr"]["has_hazard_keyword"]]

        return {
            "sheet_id": sheet_id,
            "dimensions": {"width": w, "height": h},
            "elapsed_seconds": round(elapsed, 2),
            "circles_detected": len(circles),
            "candidates": candidates,
            "keyword_hits": len(keyword_hits),
            "hit_ratio": round(len(keyword_hits) / len(circles), 3) if circles else 0.0,
        }
