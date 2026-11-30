"""End-to-End Sanborn Map Sheet Scanner and Spatial GIS Pipeline.

Scans full-resolution historical Sanborn sheets (e.g. 7000x9000 px),
applies tiled hybrid detection (YOLO/Hough + RapidOCR),
merges cross-tile detections with Global Non-Maximum Suppression (NMS),
and outputs georeferenced GeoJSON/CSV datasets with annotated map visualizations.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from georeferencer import SanbornGeoreferencer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("scan_full_sheet")

HAZARD_LEXICON = [
    r"\bOIL\b",
    r"\bGAS\b",
    r"\bGASOLINE\b",
    r"\bBENZINE\b",
    r"\bNAPHTHA\b",
    r"\bSTORAGE\b",
    r"\bTANK\b",
    r"\bTANKS\b",
    r"\bBOILER\b",
    r"\bWATER\b",
    r"\bCAP\b",
    r"\bBBLS\b",
    r"\bREFINERY\b",
    r"\bCHEMICAL\b",
]


class FullSheetScanner:
    """Sliding-window scanner for high-resolution historical cartographic sheets."""

    def __init__(
        self,
        tile_size: int = 512,
        overlap: int = 64,
        nms_iou_threshold: float = 0.35,
        confidence_threshold: float = 0.40,
    ):
        self.tile_size = tile_size
        self.overlap = overlap
        self.nms_iou_threshold = nms_iou_threshold
        self.confidence_threshold = confidence_threshold

        # Initialize OCR engine
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr = RapidOCR()
            logger.info("RapidOCR initialized successfully.")
        except Exception as e:
            logger.warning("RapidOCR initialization failed (%s); OCR disabled.", e)
            self.ocr = None

    def slice_tiles(self, img_h: int, img_w: int) -> List[Tuple[int, int, int, int]]:
        """Compute bounding coordinates (x1, y1, x2, y2) for all sliding window tiles."""
        step = self.tile_size - self.overlap
        tiles = []
        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                x2 = min(x + self.tile_size, img_w)
                y2 = min(y + self.tile_size, img_h)
                x1 = max(0, x2 - self.tile_size)
                y1 = max(0, y2 - self.tile_size)
                tiles.append((x1, y1, x2, y2))
        return tiles

    def detect_in_tile(
        self, tile_img: np.ndarray, tile_x1: int, tile_y1: int
    ) -> List[Dict[str, Any]]:
        """Run geometric circle detection and OCR on an individual tile."""
        detections: List[Dict[str, Any]] = []

        # 1. Circle detection via calibrated Hough Transform
        gray = cv2.cvtColor(tile_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=45,
            param1=110,
            param2=55,
            minRadius=15,
            maxRadius=120,
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0, :]:
                cx, cy, r = int(c[0]), int(c[1]), int(c[2])
                # Convert to full-sheet pixel coordinates
                sheet_x = tile_x1 + cx - r
                sheet_y = tile_y1 + cy - r
                sheet_w = 2 * r
                sheet_h = 2 * r

                # Perform localized OCR around candidate tank
                sub_y1 = max(0, cy - r - 10)
                sub_y2 = min(tile_img.shape[0], cy + r + 25)
                sub_x1 = max(0, cx - r - 10)
                sub_x2 = min(tile_img.shape[1], cx + r + 10)
                sub_crop = tile_img[sub_y1:sub_y2, sub_x1:sub_x2]

                ocr_label = ""
                matched_keyword = ""
                if self.ocr and sub_crop.size > 0:
                    try:
                        ocr_res, _ = self.ocr(sub_crop)
                        if ocr_res:
                            for item in ocr_res:
                                text = str(item[1]).strip().upper()
                                for pat in HAZARD_LEXICON:
                                    if re.search(pat, text):
                                        ocr_label = text
                                        matched_keyword = pat.replace(r"\b", "")
                                        break
                    except Exception:
                        pass

                conf = 0.85 if matched_keyword else 0.65
                hazard_note = f"Tank verified with text: '{ocr_label}'" if ocr_label else "Circular tank structure"

                detections.append(
                    {
                        "bbox": [sheet_x, sheet_y, sheet_w, sheet_h],
                        "class_name": "tanque_circular",
                        "confidence": conf,
                        "ocr_text": ocr_label,
                        "hazard_keyword": matched_keyword,
                        "description": hazard_note,
                    }
                )

        # 2. Standalone OCR for isolated hazard text labels
        if self.ocr:
            try:
                ocr_res, _ = self.ocr(tile_img)
                if ocr_res:
                    for item in ocr_res:
                        poly, text, conf_score = item[0], str(item[1]).strip().upper(), float(item[2])
                        for pat in HAZARD_LEXICON:
                            if re.search(pat, text):
                                xs = [pt[0] for pt in poly]
                                ys = [pt[1] for pt in poly]
                                lx = min(xs)
                                ly = min(ys)
                                lw = max(xs) - lx
                                lh = max(ys) - ly

                                sheet_lx = tile_x1 + int(lx)
                                sheet_ly = tile_y1 + int(ly)
                                detections.append(
                                    {
                                        "bbox": [sheet_lx, sheet_ly, int(lw), int(lh)],
                                        "class_name": "rotulo_tanque",
                                        "confidence": round(conf_score, 3),
                                        "ocr_text": text,
                                        "hazard_keyword": pat.replace(r"\b", ""),
                                        "description": f"Historical hazard label: '{text}'",
                                    }
                                )
                                break
            except Exception:
                pass

        return detections

    def apply_nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply Global Non-Maximum Suppression (NMS) to eliminate duplicate detections across overlapping tiles."""
        if not detections:
            return []

        boxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h
            union = areas[i] + areas[order[1:]] - intersection
            iou = intersection / np.maximum(union, 1e-6)

            inds = np.where(iou <= self.nms_iou_threshold)[0]
            order = order[inds + 1]

        filtered = [detections[k] for k in keep]
        logger.info("Global NMS: Reduced %d raw detections -> %d unique assets", len(detections), len(filtered))
        return filtered

    def scan_sheet(
        self,
        image_path: Path,
        georeferencer: SanbornGeoreferencer,
        output_dir: Path = Path("data/gis"),
        sheet_id: str = "Sanborn",
        year: int = 1891,
    ) -> Dict[str, Any]:
        """Execute complete scan, NMS, georeferencing, and artifact generation."""
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading map sheet: %s", image_path)
        start_time = time.time()
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Failed to load image at {image_path}")

        img_h, img_w = img.shape[:2]
        logger.info("Sheet dimensions: %d x %d pixels", img_w, img_h)

        tiles = self.slice_tiles(img_h, img_w)
        logger.info("Generated %d tiles (%dx%d with %dpx overlap)", len(tiles), self.tile_size, self.tile_size, self.overlap)

        raw_detections: List[Dict[str, Any]] = []
        for idx, (x1, y1, x2, y2) in enumerate(tiles):
            tile_crop = img[y1:y2, x1:x2]
            tile_dets = self.detect_in_tile(tile_crop, x1, y1)
            raw_detections.extend(tile_dets)

        # Apply Global NMS
        unique_detections = self.apply_nms(raw_detections)
        elapsed_sec = time.time() - start_time
        logger.info("Scan completed in %.2f seconds (%d hazard assets localized)", elapsed_sec, len(unique_detections))

        # Convert to Georeferenced GeoJSON
        geojson_doc = georeferencer.georeference_detections(
            unique_detections, parent_sheet=sheet_id, year=year, geometry_mode="Polygon"
        )

        # Save GeoJSON & CSV
        geojson_path = output_dir / f"{sheet_id}_hazards.geojson"
        csv_path = output_dir / f"{sheet_id}_hazards.csv"
        georeferencer.export_geojson(geojson_doc, geojson_path)
        georeferencer.export_csv(geojson_doc, csv_path)

        # Draw annotated downscaled preview
        scale = 0.25  # 25% scale for lightweight preview
        preview_img = cv2.resize(img, (0, 0), fx=scale, fy=scale)
        for det in unique_detections:
            bx, by, bw, bh = det["bbox"]
            px1, py1 = int(bx * scale), int(by * scale)
            px2, py2 = int((bx + bw) * scale), int((by + bh) * scale)

            color = (0, 0, 255) if det["class_name"] == "tanque_circular" else (255, 0, 0)
            cv2.rectangle(preview_img, (px1, py1), (px2, py2), color, 2)
            label = det.get("hazard_keyword") or det["class_name"]
            cv2.putText(
                preview_img,
                label,
                (px1, max(15, py1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        preview_path = output_dir / f"{sheet_id}_annotated_preview.jpg"
        cv2.imwrite(str(preview_path), preview_img)
        logger.info("Saved annotated visual preview to %s", preview_path)

        return {
            "sheet_id": sheet_id,
            "scan_time_sec": round(elapsed_sec, 2),
            "total_assets": len(unique_detections),
            "geojson_file": str(geojson_path),
            "csv_file": str(csv_path),
            "preview_image": str(preview_path),
            "geojson_data": geojson_doc,
        }


def main():
    parser = argparse.ArgumentParser(description="End-to-end Sanborn map scanner and georeferencer")
    parser.add_argument("--image", type=Path, required=True, help="Full sheet map image")
    parser.add_argument("--sheet-id", type=str, default="1891-003", help="Sheet ID")
    parser.add_argument("--west", type=float, default=-77.0250)
    parser.add_argument("--north", type=float, default=41.2460)
    parser.add_argument("--east", type=float, default=-77.0050)
    parser.add_argument("--south", type=float, default=41.2320)
    parser.add_argument("--output-dir", type=Path, default=Path("data/gis"))
    args = parser.parse_args()

    # Load sheet to get exact dimensions
    test_img = cv2.imread(str(args.image))
    if test_img is None:
        raise FileNotFoundError(f"Image not found at {args.image}")
    h, w = test_img.shape[:2]

    geo = SanbornGeoreferencer.from_corners(
        image_width=w,
        image_height=h,
        west=args.west,
        north=args.north,
        east=args.east,
        south=args.south,
    )

    scanner = FullSheetScanner()
    scanner.scan_sheet(
        image_path=args.image,
        georeferencer=geo,
        output_dir=args.output_dir,
        sheet_id=args.sheet_id,
    )


if __name__ == "__main__":
    main()
