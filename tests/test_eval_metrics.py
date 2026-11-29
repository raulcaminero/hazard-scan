"""Unit tests for evaluation metrics engine."""

import unittest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eval_metrics import DetectionEvaluator, calculate_iou, compute_ap_11point


class TestDetectionMetrics(unittest.TestCase):
    def test_iou_identical_boxes(self):
        box1 = (0.5, 0.5, 0.2, 0.2)
        box2 = (0.5, 0.5, 0.2, 0.2)
        iou = calculate_iou(box1, box2, box_format="xywh_norm")
        self.assertAlmostEqual(iou, 1.0, places=5)

    def test_iou_disjoint_boxes(self):
        box1 = (0.2, 0.2, 0.1, 0.1)
        box2 = (0.8, 0.8, 0.1, 0.1)
        iou = calculate_iou(box1, box2, box_format="xywh_norm")
        self.assertEqual(iou, 0.0)

    def test_iou_partial_overlap(self):
        # Two 10x10 boxes overlapping by 5x10
        # Area A = 100, Area B = 100, Inter = 50, Union = 150 -> IoU = 50/150 = 1/3
        box1 = (10, 10, 20, 20)  # xyxy
        box2 = (15, 10, 25, 20)  # xyxy
        iou = calculate_iou(box1, box2, box_format="xyxy")
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=5)

    def test_perfect_evaluation(self):
        evaluator = DetectionEvaluator(iou_threshold=0.50)
        gt = {
            "img1": [
                {"class_id": 0, "bbox": (0.5, 0.5, 0.2, 0.2)},
                {"class_id": 1, "bbox": (0.2, 0.2, 0.1, 0.05)},
            ]
        }
        pred = {
            "img1": [
                {"class_id": 0, "bbox": (0.5, 0.5, 0.2, 0.2), "confidence": 0.95},
                {"class_id": 1, "bbox": (0.2, 0.2, 0.1, 0.05), "confidence": 0.90},
            ]
        }
        res = evaluator.evaluate_detections(gt, pred)
        self.assertEqual(res["per_class"]["tanque_circular"]["precision"], 1.0)
        self.assertEqual(res["per_class"]["tanque_circular"]["recall"], 1.0)
        self.assertEqual(res["per_class"]["tanque_circular"]["f1_score"], 1.0)
        self.assertEqual(res["per_class"]["rotulo_tanque"]["f1_score"], 1.0)
        self.assertIn("TARGET_MET", res["overall_status"])

    def test_false_positive_and_negative(self):
        evaluator = DetectionEvaluator(iou_threshold=0.50)
        gt = {
            "img1": [
                {"class_id": 0, "bbox": (0.2, 0.2, 0.1, 0.1)},  # Missed (FN)
            ]
        }
        pred = {
            "img1": [
                {"class_id": 0, "bbox": (0.8, 0.8, 0.1, 0.1), "confidence": 0.90},  # Spurious (FP)
            ]
        }
        res = evaluator.evaluate_detections(gt, pred)
        m = res["per_class"]["tanque_circular"]
        self.assertEqual(m["true_positives"], 0)
        self.assertEqual(m["false_positives"], 1)
        self.assertEqual(m["false_negatives"], 1)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1_score"], 0.0)
        self.assertIn("NEEDS_REFINEMENT", res["overall_status"])

    def test_ap_11point_interpolation(self):
        # Perfect PR curve
        ap = compute_ap_11point([1.0, 1.0, 1.0], [0.2, 0.5, 1.0])
        self.assertAlmostEqual(ap, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
