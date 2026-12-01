"""Unit tests for Fase 3 Active Learning & Cross-Modal Hard-Example Mining Pipeline."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from active_learning import (
    ActiveLearningMiner,
    compute_acquisition_score,
    compute_box_iou,
    compute_confidence_uncertainty,
    compute_cross_modal_disagreement,
)


class TestActiveLearning(unittest.TestCase):
    def test_compute_box_iou(self):
        self.assertAlmostEqual(compute_box_iou([10, 10, 40, 40], [10, 10, 40, 40]), 1.0)
        self.assertAlmostEqual(compute_box_iou([0, 0, 10, 10], [50, 50, 10, 10]), 0.0)
        # 50% horizontal overlap on 20x20 boxes -> inter=200, union=600 -> 1/3
        self.assertAlmostEqual(compute_box_iou([0, 0, 20, 20], [10, 0, 20, 20]), 1.0 / 3.0, places=4)

    def test_compute_confidence_uncertainty(self):
        # Empty detections -> 0 uncertainty
        self.assertEqual(compute_confidence_uncertainty([]), 0.0)
        # Right at decision boundary 0.40 -> peak uncertainty 1.0
        self.assertAlmostEqual(compute_confidence_uncertainty([0.40]), 1.0)
        # High confidence 0.95 -> very low uncertainty
        self.assertLess(compute_confidence_uncertainty([0.95]), 0.15)
        # Uncertainty at 0.42 must strictly exceed certainty at 0.92
        self.assertGreater(
            compute_confidence_uncertainty([0.42]),
            compute_confidence_uncertainty([0.92]),
        )

    def test_cross_modal_disagreement_symbolic_only(self):
        sym = [
            {
                "bbox": [50, 50, 80, 20],
                "class_name": "rotulo_tanque",
                "confidence": 0.90,
                "category": "petroleum_fuels",
            }
        ]
        score, reason = compute_cross_modal_disagreement([], sym)
        self.assertGreaterEqual(score, 0.75)
        self.assertEqual(reason, "symbolic_only_possible_fn")

    def test_cross_modal_disagreement_neural_only(self):
        yolo = [
            {
                "bbox": [100, 100, 60, 60],
                "class_name": "tanque_circular",
                "confidence": 0.45,
            }
        ]
        score, reason = compute_cross_modal_disagreement(yolo, [])
        self.assertGreaterEqual(score, 0.65)
        self.assertEqual(reason, "neural_only_possible_domain_fp")

    def test_cross_modal_disagreement_consensus(self):
        yolo = [{"bbox": [100, 100, 60, 60], "class_name": "tanque_circular", "confidence": 0.92}]
        sym = [{"bbox": [102, 101, 58, 59], "class_name": "tanque_circular", "confidence": 0.85}]
        score, reason = compute_cross_modal_disagreement(yolo, sym)
        self.assertEqual(score, 0.0)
        self.assertEqual(reason, "cross_modal_consensus")

    def test_acquisition_score_prioritizes_uncertain_disagreement(self):
        # Consensus high-confidence tile
        easy = compute_acquisition_score(
            [{"bbox": [10, 10, 50, 50], "class_name": "tanque_circular", "confidence": 0.95}],
            [{"bbox": [12, 12, 48, 48], "class_name": "tanque_circular", "confidence": 0.88}],
        )
        # Hard domain-shift tile (uncertain YOLO + uncorroborated OCR/Hough mismatch)
        hard = compute_acquisition_score(
            [{"bbox": [10, 10, 50, 50], "class_name": "tanque_circular", "confidence": 0.41}],
            [
                {
                    "bbox": [250, 250, 90, 20],
                    "class_name": "rotulo_tanque",
                    "confidence": 0.85,
                    "category": "petroleum_fuels",
                }
            ],
        )
        self.assertGreater(hard["acquisition_score"], easy["acquisition_score"])

    def test_slice_sheet_coverage(self):
        miner = ActiveLearningMiner(model_path=Path("nonexistent_model.pt"), tile_size=512, overlap=64)
        tiles = miner.slice_sheet(1024, 1536)
        self.assertGreaterEqual(len(tiles), 6)
        for x1, y1, x2, y2 in tiles:
            self.assertLessEqual(x2, 1536)
            self.assertLessEqual(y2, 1024)
            self.assertEqual(x2 - x1, 512)
            self.assertEqual(y2 - y1, 512)

    def test_mine_sheets_exports_valid_artifacts(self):
        """End-to-end test on synthetic image with a clear circular tank shape."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = np.full((600, 600, 3), 240, dtype=np.uint8)
            # Draw bold circular tank geometry so Hough triggers reliably without YOLO weights
            cv2.circle(img, (250, 250), 45, (20, 20, 20), 3)
            sheet_path = tmp / "synthetic_sf_sheet.jpg"
            cv2.imwrite(str(sheet_path), img)

            out_dir = tmp / "al_out"
            miner = ActiveLearningMiner(model_path=tmp / "missing.pt", tile_size=512, overlap=64)
            miner.yolo_model = None  # Force deterministic symbolic-only test

            summary = miner.mine_sheets([sheet_path], out_dir, city_name="Test City", top_k=2)

            self.assertGreaterEqual(summary["total_tiles_scanned"], 1)
            self.assertTrue((out_dir / "queue_manifest.json").exists())
            self.assertTrue((out_dir / "label_studio_active_queue.json").exists())

            manifest = json.loads((out_dir / "queue_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["city"], "Test City")
            self.assertGreaterEqual(manifest["selected_hard_examples"], 1)


if __name__ == "__main__":
    unittest.main()
