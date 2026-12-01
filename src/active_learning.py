"""Active Learning & Cross-Modal Hard-Example Mining Pipeline (Fase 3).

Identifies high-uncertainty and domain-shift tiles on unseen U.S. cities by combining:
  1. Epistemic confidence uncertainty from the trained YOLOv11 detector (boundary band [0.20, 0.60]).
  2. Cross-modal disagreement between neural detections (YOLO) and geometric/semantic
     detectors (Hough Circle Transform + Fase 2 HistoricalMapOCR).
  3. Multi-hazard density & ASTM regulatory diversity signal.

Outputs a prioritized human-in-the-loop annotation queue (Label Studio JSON + YOLO .txt
pre-labels + ranked manifest) so annotation effort focuses strictly on maximum-information tiles.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from historical_ocr import HistoricalMapOCR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("active_learning")

PROJECT_DIR = Path(__file__).parent.parent
DEFAULT_MODEL_ONNX = PROJECT_DIR / "models" / "best.onnx"
DEFAULT_MODEL_PT = PROJECT_DIR / "models" / "best.pt"

CLASS_ID_TO_NAME = {
    0: "tanque_circular",
    1: "rotulo_tanque",
}
NAME_TO_CLASS_ID = {v: k for k, v in CLASS_ID_TO_NAME.items()}


def compute_box_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two [x, y, w, h] pixel bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_confidence_uncertainty(
    confidences: List[float],
    boundary: float = 0.40,
    band_half_width: float = 0.25,
) -> float:
    """Compute epistemic uncertainty score in [0, 1] for detections near decision boundary."""
    if not confidences:
        return 0.0

    scores = []
    for c in confidences:
        dist = abs(float(c) - boundary)
        if dist <= band_half_width:
            scores.append(1.0 - (dist / band_half_width))
        else:
            scores.append(0.10 * max(0.0, 1.0 - dist))
    return round(float(max(scores)), 4)


def compute_cross_modal_disagreement(
    yolo_boxes: List[Dict[str, Any]],
    symbolic_boxes: List[Dict[str, Any]],
    iou_match_threshold: float = 0.25,
) -> Tuple[float, str]:
    """Quantify disagreement between neural (YOLO) and symbolic (Hough + HistoricalMapOCR) cues.

    Returns:
        Tuple of (disagreement_score in [0, 1], human-readable reason string).
    """
    n_yolo = len(yolo_boxes)
    n_sym = len(symbolic_boxes)

    if n_yolo == 0 and n_sym == 0:
        return 0.0, "clean_background"

    if n_yolo == 0 and n_sym > 0:
        # Symbolic detector (OCR or Hough) found hazards that YOLO missed (False Negative risk)
        has_ocr = any(b.get("class_name") == "rotulo_tanque" for b in symbolic_boxes)
        score = min(1.0, 0.75 + 0.10 * min(n_sym, 3)) if has_ocr else min(0.85, 0.55 + 0.10 * min(n_sym, 3))
        reason = "symbolic_only_possible_fn" if has_ocr else "hough_only_unconfirmed_tank"
        return round(score, 4), reason

    if n_yolo > 0 and n_sym == 0:
        # YOLO triggered without OCR or Hough confirmation (Domain-shift False Positive risk)
        max_conf = max(float(b.get("confidence", 0.0)) for b in yolo_boxes)
        score = 0.70 if max_conf < 0.65 else 0.50
        return round(score, 4), "neural_only_possible_domain_fp"

    # Both modalities produced candidates: measure unmatched ratio
    matched_yolo = 0
    for yb in yolo_boxes:
        if any(compute_box_iou(yb["bbox"], sb["bbox"]) >= iou_match_threshold for sb in symbolic_boxes):
            matched_yolo += 1

    matched_sym = 0
    for sb in symbolic_boxes:
        if any(compute_box_iou(sb["bbox"], yb["bbox"]) >= iou_match_threshold for yb in yolo_boxes):
            matched_sym += 1

    total = n_yolo + n_sym
    unmatched = (n_yolo - matched_yolo) + (n_sym - matched_sym)
    disagreement = unmatched / float(total) if total > 0 else 0.0

    if disagreement >= 0.60:
        reason = "high_cross_modal_divergence"
    elif disagreement > 0.0:
        reason = "partial_modal_mismatch"
    else:
        reason = "cross_modal_consensus"

    return round(float(disagreement), 4), reason


def compute_acquisition_score(
    yolo_boxes: List[Dict[str, Any]],
    symbolic_boxes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute unified Active Learning Acquisition Score A(t) in [0, 1]."""
    yolo_confs = [float(b.get("confidence", 0.0)) for b in yolo_boxes]
    u_conf = compute_confidence_uncertainty(yolo_confs)
    d_modal, reason = compute_cross_modal_disagreement(yolo_boxes, symbolic_boxes)

    # Diversity / density signal
    categories = {
        str(b.get("category", ""))
        for b in (yolo_boxes + symbolic_boxes)
        if b.get("category")
    }
    total_objs = len(yolo_boxes) + len(symbolic_boxes)
    n_dens = min(1.0, (0.25 * len(categories)) + (0.15 * min(total_objs, 4)))

    acquisition = min(1.0, 0.45 * u_conf + 0.40 * d_modal + 0.15 * n_dens)

    return {
        "acquisition_score": round(acquisition, 4),
        "confidence_uncertainty": round(u_conf, 4),
        "cross_modal_disagreement": round(d_modal, 4),
        "density_novelty": round(n_dens, 4),
        "disagreement_reason": reason,
    }


class ActiveLearningMiner:
    """Scans unseen cartographic sheets and mines high-leverage tiles for human annotation."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        tile_size: int = 512,
        overlap: int = 64,
        yolo_conf_threshold: float = 0.18,
    ):
        self.tile_size = tile_size
        self.overlap = overlap
        self.yolo_conf_threshold = yolo_conf_threshold

        # Load YOLOv11 detector if available
        self.yolo_model = None
        resolved_model = self._resolve_model_path(model_path)
        if resolved_model is not None:
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(str(resolved_model), task="detect")
                logger.info("Loaded YOLOv11 detector from %s", resolved_model)
            except Exception as e:
                logger.warning("Could not load YOLO model (%s); running symbolic-only mode.", e)

        # Load Fase 2 HistoricalMapOCR
        self.ocr_engine = HistoricalMapOCR(
            use_clahe=True,
            multi_orientation=True,
            confidence_threshold=0.50,
        )

    @staticmethod
    def _resolve_model_path(model_path: Optional[Path]) -> Optional[Path]:
        if model_path and Path(model_path).exists():
            return Path(model_path)
        if DEFAULT_MODEL_PT.exists():
            return DEFAULT_MODEL_PT
        if DEFAULT_MODEL_ONNX.exists():
            return DEFAULT_MODEL_ONNX
        return None

    def slice_sheet(self, img_h: int, img_w: int) -> List[Tuple[int, int, int, int]]:
        """Generate (x1, y1, x2, y2) sliding window tiles."""
        step = self.tile_size - self.overlap
        tiles: List[Tuple[int, int, int, int]] = []
        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                x2 = min(x + self.tile_size, img_w)
                y2 = min(y + self.tile_size, img_h)
                x1 = max(0, x2 - self.tile_size)
                y1 = max(0, y2 - self.tile_size)
                tiles.append((x1, y1, x2, y2))
        return tiles

    def _run_yolo_on_tile(self, tile_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if self.yolo_model is None:
            return []
        dets: List[Dict[str, Any]] = []
        try:
            results = self.yolo_model.predict(
                source=tile_bgr,
                conf=self.yolo_conf_threshold,
                verbose=False,
            )
            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None:
                    for b in boxes:
                        xyxy = b.xyxy[0].cpu().numpy().tolist()
                        conf = float(b.conf[0].cpu().numpy())
                        cls_id = int(b.cls[0].cpu().numpy())
                        x1, y1, x2, y2 = xyxy
                        dets.append(
                            {
                                "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                                "class_id": cls_id,
                                "class_name": CLASS_ID_TO_NAME.get(cls_id, f"class_{cls_id}"),
                                "confidence": round(conf, 4),
                                "source": "yolov11",
                            }
                        )
        except Exception as e:
            logger.debug("YOLO inference error: %s", e)
        return dets

    def _run_symbolic_on_tile(self, tile_bgr: np.ndarray) -> List[Dict[str, Any]]:
        dets: List[Dict[str, Any]] = []

        # 1. Circular Hough Transform
        gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=35,
            param1=100,
            param2=55,
            minRadius=15,
            maxRadius=120,
        )
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0, :]:
                cx, cy, r = int(c[0]), int(c[1]), int(c[2])
                dets.append(
                    {
                        "bbox": [max(0, cx - r), max(0, cy - r), 2 * r, 2 * r],
                        "class_id": 0,
                        "class_name": "tanque_circular",
                        "confidence": 0.65,
                        "category": "storage_infrastructure",
                        "source": "hough_geometry",
                    }
                )

        # 2. HistoricalMapOCR (Fase 2)
        ocr_dets = self.ocr_engine.scan_patch(tile_bgr, try_rotations=True)
        for od in ocr_dets:
            dets.append(
                {
                    "bbox": od["bbox"],
                    "class_id": 1,
                    "class_name": "rotulo_tanque",
                    "confidence": od["confidence"],
                    "category": od["category"],
                    "matched_keyword": od["matched_keyword"],
                    "raw_ocr_text": od["raw_ocr_text"],
                    "source": "historical_ocr",
                }
            )
        return dets

    def mine_sheets(
        self,
        sheet_paths: List[Path],
        output_dir: Path,
        city_name: str = "San Francisco, CA",
        top_k: int = 12,
    ) -> Dict[str, Any]:
        """Run active learning mining over a list of unseen sheets and export ranked queue."""
        t0 = time.time()
        output_dir = Path(output_dir)
        tiles_dir = output_dir / "tiles"
        labels_dir = output_dir / "labels"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        candidates: List[Dict[str, Any]] = []
        total_tiles_scanned = 0
        total_yolo_dets = 0
        total_symbolic_dets = 0

        for sheet_path in sheet_paths:
            img = cv2.imread(str(sheet_path))
            if img is None:
                logger.warning("Skipping unreadable image: %s", sheet_path)
                continue
            h, w = img.shape[:2]
            sheet_stem = sheet_path.stem
            tile_coords = self.slice_sheet(h, w)
            logger.info("Mining %s (%dx%d px, %d tiles)...", sheet_path.name, w, h, len(tile_coords))

            for tidx, (x1, y1, x2, y2) in enumerate(tile_coords):
                total_tiles_scanned += 1
                tile_bgr = img[y1:y2, x1:x2]
                yolo_dets = self._run_yolo_on_tile(tile_bgr)
                sym_dets = self._run_symbolic_on_tile(tile_bgr)

                total_yolo_dets += len(yolo_dets)
                total_symbolic_dets += len(sym_dets)

                if not yolo_dets and not sym_dets:
                    continue

                scores = compute_acquisition_score(yolo_dets, sym_dets)
                tile_name = f"{sheet_stem}_t{tidx:04d}.jpg"

                candidates.append(
                    {
                        "tile_name": tile_name,
                        "parent_sheet": sheet_path.name,
                        "tile_bbox_in_sheet": [x1, y1, x2 - x1, y2 - y1],
                        "tile_shape": [tile_bgr.shape[1], tile_bgr.shape[0]],
                        **scores,
                        "yolo_detections": yolo_dets,
                        "symbolic_detections": sym_dets,
                        "_tile_bgr": tile_bgr,
                    }
                )

        # Rank descending by acquisition score
        candidates.sort(key=lambda c: c["acquisition_score"], reverse=True)
        selected = candidates[:top_k]

        label_studio_tasks: List[Dict[str, Any]] = []
        manifest_items: List[Dict[str, Any]] = []

        for rank, item in enumerate(selected, start=1):
            tile_bgr = item.pop("_tile_bgr")
            tile_name = item["tile_name"]
            tw, th = item["tile_shape"]

            # Save cropped hard-example tile
            tile_file = tiles_dir / tile_name
            cv2.imwrite(str(tile_file), tile_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

            # Export YOLO-format pre-labels (combining YOLO + symbolic candidates)
            combined_boxes = item["yolo_detections"] + item["symbolic_detections"]
            yolo_lines: List[str] = []
            ls_results: List[Dict[str, Any]] = []

            for b_idx, det in enumerate(combined_boxes):
                bx, by, bw, bh = det["bbox"]
                cls_id = int(det.get("class_id", NAME_TO_CLASS_ID.get(det["class_name"], 0)))
                cx = max(0.0, min(1.0, (bx + bw / 2.0) / float(tw)))
                cy = max(0.0, min(1.0, (by + bh / 2.0) / float(th)))
                nw = max(0.0, min(1.0, bw / float(tw)))
                nh = max(0.0, min(1.0, bh / float(th)))
                yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                ls_results.append(
                    {
                        "id": f"al_{rank}_{b_idx}",
                        "type": "rectanglelabels",
                        "from_name": "label",
                        "to_name": "image",
                        "original_width": tw,
                        "original_height": th,
                        "value": {
                            "x": round((bx / float(tw)) * 100.0, 2),
                            "y": round((by / float(th)) * 100.0, 2),
                            "width": round((bw / float(tw)) * 100.0, 2),
                            "height": round((bh / float(th)) * 100.0, 2),
                            "rotation": 0,
                            "rectanglelabels": [det["class_name"]],
                        },
                        "score": float(det.get("confidence", 0.5)),
                    }
                )

            label_file = labels_dir / f"{Path(tile_name).stem}.txt"
            label_file.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            label_studio_tasks.append(
                {
                    "data": {
                        "image": f"/data/local-files/?d=active_learning/{tile_name}",
                        "city": city_name,
                        "parent_sheet": item["parent_sheet"],
                        "priority_rank": rank,
                        "acquisition_score": item["acquisition_score"],
                        "disagreement_reason": item["disagreement_reason"],
                    },
                    "predictions": [
                        {
                            "model_version": "hazard-scan-al-v1",
                            "score": item["acquisition_score"],
                            "result": ls_results,
                        }
                    ],
                }
            )

            manifest_items.append({"priority_rank": rank, **item})

        # Clean up remaining _tile_bgr references
        for c in candidates[top_k:]:
            c.pop("_tile_bgr", None)

        elapsed = round(time.time() - t0, 2)
        summary = {
            "city": city_name,
            "sheets_mined": [p.name for p in sheet_paths],
            "total_tiles_scanned": total_tiles_scanned,
            "candidate_tiles_with_signals": len(candidates),
            "selected_hard_examples": len(selected),
            "annotation_budget_savings_pct": round(
                (1.0 - (len(selected) / max(1, total_tiles_scanned))) * 100.0, 1
            ),
            "total_yolo_detections": total_yolo_dets,
            "total_symbolic_detections": total_symbolic_dets,
            "elapsed_sec": elapsed,
            "queue": manifest_items,
        }

        manifest_path = output_dir / "queue_manifest.json"
        manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        ls_path = output_dir / "label_studio_active_queue.json"
        ls_path.write_text(json.dumps(label_studio_tasks, indent=2), encoding="utf-8")

        logger.info(
            "Active Learning completed in %.2fs: %d/%d tiles queued (%.1f%% annotation savings).",
            elapsed,
            len(selected),
            total_tiles_scanned,
            summary["annotation_budget_savings_pct"],
        )
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Active Learning Hard-Example Mining")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "samples" / "san_francisco_1905",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "active_learning" / "san_francisco_1905",
    )
    parser.add_argument("--city", type=str, default="San Francisco, CA (1905)")
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()

    sheets = sorted(args.input_dir.glob("*.jpg"))
    miner = ActiveLearningMiner()
    miner.mine_sheets(sheets, args.output_dir, city_name=args.city, top_k=args.top_k)
