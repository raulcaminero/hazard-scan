"""Evaluation Metrics Engine for Historical Map Object Detection.

Implements rigorous computer vision benchmark metrics:
- Intersection over Union (IoU)
- True Positives (TP), False Positives (FP), False Negatives (FN) matching
- Precision, Recall, and F1-Score per class
- 11-point interpolated Average Precision (AP@50) and Mean Average Precision (mAP@50)
- Automated Go/No-Go threshold evaluation based on NIW project criteria (F1 >= 0.70 target).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_metrics")

CLASS_NAMES = {
    0: "tanque_circular",
    1: "rotulo_tanque",
}


def calculate_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
    box_format: str = "xywh_norm",
) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        box_a: [xc, yc, w, h] or [x1, y1, x2, y2]
        box_b: [xc, yc, w, h] or [x1, y1, x2, y2]
        box_format: 'xywh_norm' (YOLO style) or 'xyxy' (absolute corners)

    Returns:
        float: IoU value in range [0.0, 1.0]
    """
    if box_format == "xywh_norm":
        ax1 = box_a[0] - box_a[2] / 2.0
        ay1 = box_a[1] - box_a[3] / 2.0
        ax2 = box_a[0] + box_a[2] / 2.0
        ay2 = box_a[1] + box_a[3] / 2.0

        bx1 = box_b[0] - box_b[2] / 2.0
        by1 = box_b[1] - box_b[3] / 2.0
        bx2 = box_b[0] + box_b[2] / 2.0
        by2 = box_b[1] + box_b[3] / 2.0
    elif box_format == "xyxy":
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
    else:
        raise ValueError(f"Unsupported box_format: {box_format}")

    # Determine intersection corners
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def compute_ap_11point(precisions: List[float], recalls: List[float]) -> float:
    """Compute 11-point interpolated Average Precision (PASCAL VOC standard)."""
    if not precisions or not recalls:
        return 0.0

    precisions = np.array(precisions)
    recalls = np.array(recalls)

    # Sort by recall
    indices = np.argsort(recalls)
    recalls = recalls[indices]
    precisions = precisions[indices]

    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        # Max precision for recall >= t
        valid_p = precisions[recalls >= t]
        p = np.max(valid_p) if len(valid_p) > 0 else 0.0
        ap += p / 11.0

    return float(round(ap, 4))


class DetectionEvaluator:
    """Evaluates detection model predictions against Ground Truth annotations."""

    def __init__(self, iou_threshold: float = 0.50):
        self.iou_threshold = iou_threshold

    def evaluate_detections(
        self,
        ground_truths: Dict[str, List[Dict[str, Any]]],
        predictions: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """Match predictions to ground truths and calculate metrics per class.

        Structure of entry:
            {
                "class_id": int,
                "bbox": [xc, yc, w, h],
                "confidence": float (optional for GT, required for pred)
            }
        """
        all_classes = set()
        for b_list in ground_truths.values():
            for b in b_list:
                all_classes.add(b["class_id"])
        for b_list in predictions.values():
            for b in b_list:
                all_classes.add(b["class_id"])

        class_metrics = {}
        all_ap = []

        all_image_ids = sorted(list(set(ground_truths.keys()) | set(predictions.keys())))

        for c_id in sorted(list(all_classes)):
            class_name = CLASS_NAMES.get(c_id, f"class_{c_id}")

            # Collect all GTs and preds for this class
            gt_boxes_by_img: Dict[str, List[List[float]]] = {}
            pred_boxes_by_img: Dict[str, List[Dict[str, Any]]] = {}

            total_gt = 0
            for img_id in all_image_ids:
                gt_boxes = [b["bbox"] for b in ground_truths.get(img_id, []) if b["class_id"] == c_id]
                gt_boxes_by_img[img_id] = gt_boxes
                total_gt += len(gt_boxes)

                p_boxes = [b for b in predictions.get(img_id, []) if b["class_id"] == c_id]
                pred_boxes_by_img[img_id] = p_boxes

            # Flatten and sort predictions by descending confidence
            flat_preds = []
            for img_id, p_list in pred_boxes_by_img.items():
                for p in p_list:
                    flat_preds.append({
                        "image_id": img_id,
                        "bbox": p["bbox"],
                        "confidence": float(p.get("confidence", 1.0)),
                    })
            flat_preds.sort(key=lambda x: x["confidence"], reverse=True)

            # Match predictions to GTs
            tp = 0
            fp = 0
            matched_gt = {img_id: set() for img_id in all_image_ids}

            precisions = []
            recalls = []

            for p in flat_preds:
                img_id = p["image_id"]
                p_box = p["bbox"]
                gt_list = gt_boxes_by_img.get(img_id, [])

                best_iou = 0.0
                best_gt_idx = -1

                for idx, gt_box in enumerate(gt_list):
                    if idx in matched_gt[img_id]:
                        continue
                    iou = calculate_iou(p_box, gt_box, box_format="xywh_norm")
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx

                if best_iou >= self.iou_threshold and best_gt_idx != -1:
                    tp += 1
                    matched_gt[img_id].add(best_gt_idx)
                else:
                    fp += 1

                cur_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                cur_r = tp / total_gt if total_gt > 0 else 0.0
                precisions.append(cur_p)
                recalls.append(cur_r)

            fn = total_gt - tp
            precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
            recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
            f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
            ap = compute_ap_11point(precisions, recalls)
            all_ap.append(ap)

            class_metrics[class_name] = {
                "class_id": c_id,
                "ground_truth_count": total_gt,
                "predicted_count": len(flat_preds),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "ap50": ap,
            }

        m_ap50 = round(sum(all_ap) / len(all_ap), 4) if all_ap else 0.0

        # Primary class decision check (tanque_circular)
        primary_f1 = class_metrics.get("tanque_circular", {}).get("f1_score", 0.0)
        if primary_f1 >= 0.70:
            status = "TARGET_MET (CONTINUAR: F1 >= 0.70)"
        elif primary_f1 < 0.50:
            status = "NEEDS_REFINEMENT (REPLANTEAR: F1 < 0.50)"
        else:
            status = "ACCEPTABLE (0.50 <= F1 < 0.70)"

        return {
            "iou_threshold": self.iou_threshold,
            "mean_ap50": m_ap50,
            "overall_status": status,
            "per_class": class_metrics,
        }

    def load_yolo_labels(self, labels_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
        """Load YOLO txt format labels: class_id xc yc w h [conf]."""
        labels_dir = Path(labels_dir)
        dataset = {}
        for txt_p in labels_dir.glob("*.txt"):
            boxes = []
            with open(txt_p, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        c_id = int(parts[0])
                        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                        conf = float(parts[5]) if len(parts) > 5 else 1.0
                        boxes.append({
                            "class_id": c_id,
                            "bbox": (xc, yc, w, h),
                            "confidence": conf,
                        })
            dataset[txt_p.stem] = boxes
        return dataset

    def generate_report(self, results: Dict[str, Any], output_path: Optional[Path] = None) -> str:
        """Format metrics into a scientific evaluation markdown report."""
        lines = [
            "# Informe de Evaluación Comparativa de Detección",
            "**Proyecto Hazard-Scan (Proyecto Sanborn) · Benchmark de Baselines**  ",
            f"*Umbral de IoU de evaluación:* $\\ge {results['iou_threshold']:.2f}$  ",
            f"*Mean Average Precision (mAP@50):* **{results['mean_ap50']:.4f}**  ",
            f"*Estado de Cumplimiento:* **{results['overall_status']}**  ",
            "",
            "---",
            "",
            "## 1. Métricas Cuantitativas por Clase",
            "",
            "| Clase | Ground Truth | Predicciones | TP | FP | FN | Precisión | Recall | F1-Score | AP@50 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for c_name, m in results["per_class"].items():
            lines.append(
                f"| `{c_name}` | {m['ground_truth_count']} | {m['predicted_count']} | "
                f"{m['true_positives']} | {m['false_positives']} | {m['false_negatives']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | **{m['f1_score']:.3f}** | {m['ap50']:.3f} |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## 2. Criterios de Decisión del Plan de Trabajo",
            "",
            "> [!NOTE]",
            "> **Umbrales del Proyecto:**",
            "> * **Continuar:** F1 $\\ge 0.70$ en la clase principal (`tanque_circular`).",
            "> * **Replantear / Abandonar:** F1 $< 0.50$ tras dos iteraciones.",
            f"> * **Resultado actual de la clase principal:** F1 = **{results['per_class'].get('tanque_circular', {}).get('f1_score', 0.0):.3f}**",
            "",
            "## 3. Formulación Matemática de Referencia",
            "",
            "$$\\text{Precision} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}}, \\quad \\text{Recall} = \\frac{\\text{TP}}{\\text{TP} + \\text{FN}}$$  ",
            "$$\\text{F1-Score} = 2 \\times \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$$  ",
            "$$\\text{AP} = \\frac{1}{11} \\sum_{r \\in \\{0.0, 0.1, \\dots, 1.0\\}} p_{\\text{interp}}(r)$$  ",
        ])

        report_str = "\n".join(lines)
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_str)
            logger.info("Evaluation report saved to %s", output_path)

        return report_str


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate detection metrics on YOLO format datasets")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Directory with Ground Truth txt labels")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory with Prediction txt labels")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold")
    parser.add_argument("--report-out", type=Path, default=None, help="Path to save markdown report")
    args = parser.parse_args()

    evaluator = DetectionEvaluator(iou_threshold=args.iou)
    gts = evaluator.load_yolo_labels(args.gt_dir)
    preds = evaluator.load_yolo_labels(args.pred_dir)

    metrics = evaluator.evaluate_detections(ground_truths=gts, predictions=preds)
    print("\n" + "=" * 60)
    print(f"mAP@50: {metrics['mean_ap50']:.4f}")
    print(f"Overall Status: {metrics['overall_status']}")
    print("=" * 60)
    for c_name, m in metrics["per_class"].items():
        print(f"[{c_name}] Precision: {m['precision']:.3f} | Recall: {m['recall']:.3f} | F1: {m['f1_score']:.3f} | AP50: {m['ap50']:.3f}")

    if args.report_out:
        evaluator.generate_report(metrics, output_path=args.report_out)
