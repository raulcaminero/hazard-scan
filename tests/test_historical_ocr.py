"""Unit tests for HistoricalMapOCR Engine and ASTM Hazard Matcher."""

import sys
from pathlib import Path
import unittest

import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from historical_ocr import (
    HistoricalMapOCR,
    compute_levenshtein,
    fuzzy_similarity,
    normalize_historical_typography,
)


class TestHistoricalOCR(unittest.TestCase):
    def setUp(self):
        self.ocr_engine = HistoricalMapOCR(use_clahe=True, multi_orientation=False)

    def test_normalize_historical_typography(self):
        """Verify common 19th-century OCR character confusion normalization."""
        self.assertEqual(normalize_historical_typography("0IL"), "OIL")
        self.assertEqual(normalize_historical_typography("GAS0LINE"), "GASOLINE")
        self.assertEqual(normalize_historical_typography("8BLS"), "BBLS")
        self.assertEqual(normalize_historical_typography("BENZ1NE"), "BENZINE")
        self.assertEqual(normalize_historical_typography("$TORAGE"), "STORAGE")
        self.assertEqual(normalize_historical_typography("@CID"), "ACID")
        self.assertEqual(normalize_historical_typography("KER0SENE"), "KEROSENE")

    def test_levenshtein_distance(self):
        """Verify dynamic programming string edit distance computation."""
        self.assertEqual(compute_levenshtein("OIL", "OIL"), 0)
        self.assertEqual(compute_levenshtein("KEROSENE", "KEROSINE"), 1)
        self.assertEqual(compute_levenshtein("GASOLINE", "GASLINE"), 1)
        self.assertEqual(compute_levenshtein("", "TEST"), 4)

        # Symmetry
        self.assertEqual(
            compute_levenshtein("STORAGE", "STORAG"),
            compute_levenshtein("STORAG", "STORAGE"),
        )

    def test_fuzzy_similarity_bounds(self):
        """Verify similarity score falls within [0.0, 1.0]."""
        self.assertAlmostEqual(fuzzy_similarity("OIL", "OIL"), 1.0)
        self.assertGreater(fuzzy_similarity("KEROSENE", "KEROSINE"), 0.85)
        self.assertLess(fuzzy_similarity("OIL", "WATER"), 0.40)

    def test_fuzzy_match_exact_lexicon(self):
        """Verify exact keyword matching against ASTM taxonomy."""
        m_oil = self.ocr_engine.match_lexicon("OIL TANK")
        self.assertIsNotNone(m_oil)
        self.assertEqual(m_oil["matched_keyword"], "OIL")
        self.assertEqual(m_oil["category"], "petroleum_fuels")

        m_chem = self.ocr_engine.match_lexicon("ACID STORE")
        self.assertIsNotNone(m_chem)
        self.assertEqual(m_chem["matched_keyword"], "ACID")
        self.assertEqual(m_chem["category"], "solvents_chemicals")

        m_dyn = self.ocr_engine.match_lexicon("DYNAMITE")
        self.assertIsNotNone(m_dyn)
        self.assertEqual(m_dyn["matched_keyword"], "DYNAMITE")
        self.assertEqual(m_dyn["category"], "explosives_combustibles")

    def test_fuzzy_match_with_typos(self):
        """Verify robust detection of historical typos and leetspeak OCR reads."""
        m_oil = self.ocr_engine.match_lexicon("0IL")
        self.assertIsNotNone(m_oil)
        self.assertEqual(m_oil["matched_keyword"], "OIL")

        m_gas = self.ocr_engine.match_lexicon("GAS0LINE")
        self.assertIsNotNone(m_gas)
        self.assertEqual(m_gas["matched_keyword"], "GASOLINE")

        m_kero = self.ocr_engine.match_lexicon("KER0SENE")
        self.assertIsNotNone(m_kero)
        self.assertEqual(m_kero["matched_keyword"], "KEROSENE")

        m_benz = self.ocr_engine.match_lexicon("BENZ1NE")
        self.assertIsNotNone(m_benz)
        self.assertEqual(m_benz["matched_keyword"], "BENZINE")

    def test_short_word_false_positive_rejection(self):
        """Ensure short arbitrary words do not trigger false positive hazard hits."""
        self.assertIsNone(self.ocr_engine.match_lexicon("IN"))
        self.assertIsNone(self.ocr_engine.match_lexicon("ON"))
        self.assertIsNone(self.ocr_engine.match_lexicon("AT"))
        self.assertIsNone(self.ocr_engine.match_lexicon("TO"))
        self.assertIsNone(self.ocr_engine.match_lexicon("IS"))

    def test_box_rotation_mapping_clockwise(self):
        """Verify polygon coordinate transformation from 90 deg clockwise back to 0 deg."""
        h, w = 1000, 800
        # In 90 deg clockwise rotated image (dims 800 x 1000):
        # A point at rx=200, ry=300
        # Formula: orig_x = ry = 300, orig_y = h - 1 - rx = 1000 - 1 - 200 = 799
        box = [[200, 300], [250, 300], [250, 350], [200, 350]]
        mapped = self.ocr_engine.rotate_box_to_original(box, cv2.ROTATE_90_CLOCKWISE, h, w)
        self.assertEqual(mapped[0], [300, 799])

    def test_box_rotation_mapping_counter_clockwise(self):
        """Verify polygon coordinate transformation from 90 deg counter-clockwise back to 0 deg."""
        h, w = 1000, 800
        # In 90 deg counter-clockwise rotated image:
        # Formula: orig_y = rx, orig_x = w - 1 - ry
        box = [[200, 300]]
        mapped = self.ocr_engine.rotate_box_to_original(box, cv2.ROTATE_90_COUNTERCLOCKWISE, h, w)
        self.assertEqual(mapped[0], [800 - 1 - 300, 200])

    def test_image_enhancement_shape_and_type(self):
        """Verify CLAHE and background normalization preserve matrix dimensions and types."""
        synthetic_img = np.ones((100, 100, 3), dtype=np.uint8) * 180
        enhanced = self.ocr_engine.enhance_contrast(synthetic_img)
        self.assertEqual(enhanced.shape, synthetic_img.shape)
        self.assertEqual(enhanced.dtype, np.uint8)

        normalized = self.ocr_engine.normalize_background(synthetic_img)
        self.assertEqual(normalized.shape, synthetic_img.shape)
        self.assertEqual(normalized.dtype, np.uint8)

    def test_deduplicate_detections(self):
        """Verify Non-Maximum Suppression removes duplicate overlapping bounding boxes."""
        dets = [
            {
                "bbox": [100, 100, 50, 20],
                "confidence": 0.95,
                "matched_keyword": "OIL",
            },
            {
                "bbox": [102, 101, 48, 19],  # High overlap with above
                "confidence": 0.70,
                "matched_keyword": "OIL",
            },
            {
                "bbox": [300, 400, 60, 25],  # Disjoint
                "confidence": 0.90,
                "matched_keyword": "STORAGE",
            },
        ]
        kept = self.ocr_engine.deduplicate_detections(dets, iou_thresh=0.35)
        self.assertEqual(len(kept), 2)
        # Higher confidence duplicate should be preserved
        self.assertEqual(kept[0]["confidence"], 0.95)
        self.assertEqual(kept[1]["confidence"], 0.90)


if __name__ == "__main__":
    unittest.main()
