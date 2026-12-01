"""Historical Map OCR Engine (Fase 2 Refinement).

Provides specialized OCR preprocessing, multi-orientation scanning (0°, 90°, 270°),
historical typography normalization, and fuzzy lexicon matching for 19th/early-20th century
Sanborn fire insurance maps according to ASTM E1527-21 and EPA Brownfields taxonomies.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
    RAPIDOCR_AVAILABLE = True
except ImportError:
    RAPIDOCR_AVAILABLE = False

logger = logging.getLogger("historical_ocr")

# ASTM E1527-21 & EPA Brownfields Historical Cartographic Hazard Taxonomy
ASTM_HAZARD_TAXONOMY: Dict[str, List[str]] = {
    "petroleum_fuels": [
        "OIL", "GASOLINE", "KEROSENE", "BENZINE", "NAPHTHA", "PETROLEUM",
        "CRUDE", "LUBRICATING", "TAR", "ASPHALT", "GAS", "DIESEL", "FUEL",
    ],
    "solvents_chemicals": [
        "CHEMICAL", "ACID", "BENZOL", "BENZENE", "VARNISH", "PAINT",
        "TURPENTINE", "ALCOHOL", "ETHER", "DISTILLERY", "AMMONIA", "CHLORINE",
        "SOLVENT", "CREOSOTE", "DYE", "DYEING", "SULPHUR",
    ],
    "explosives_combustibles": [
        "DYNAMITE", "GUNPOWDER", "EXPLOSIVE", "CARBIDE", "ACETYLENE", "NITRATE",
    ],
    "metals_heavy_industry": [
        "LEAD", "SMELTER", "FOUNDRY", "ARSENIC", "TANNERY", "ZINC", "COPPER",
    ],
    "storage_infrastructure": [
        "STORAGE", "TANK", "TANKS", "STANDPIPE", "BOILER", "REFINERY",
        "BBLS", "BARRELS", "GALS", "GALLONS", "CAPACITY", "CAP", "WATER TANK",
    ],
}

# Inverted index for fast category lookup
KEYWORD_TO_CATEGORY: Dict[str, str] = {}
for category, keywords in ASTM_HAZARD_TAXONOMY.items():
    for kw in keywords:
        KEYWORD_TO_CATEGORY[kw] = category

# Character substitution map for OCR misreads on 19th-century typography
TYPO_MAPPING = {
    "0": "O",
    "1": "I",
    "|": "I",
    "!": "I",
    "5": "S",
    "8": "B",
    "@": "A",
    "$": "S",
}


ROTATION_NONE = -1
ROTATION_90_CW = cv2.ROTATE_90_CLOCKWISE
ROTATION_90_CCW = cv2.ROTATE_90_COUNTERCLOCKWISE


def normalize_historical_typography(text: str) -> str:
    """Normalize common OCR character confusions on 19th century typography."""
    cleaned = text.strip().upper()
    # Replace digits and punctuation resembling letters
    chars = []
    for ch in cleaned:
        chars.append(TYPO_MAPPING.get(ch, ch))
    result = "".join(chars)
    # Remove non-alphanumeric noise except spaces and hyphens
    result = re.sub(r"[^A-Z0-9\s\-]", "", result)
    return result


def compute_levenshtein(s1: str, s2: str) -> int:
    """Compute dynamic programming Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return compute_levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def fuzzy_similarity(s1: str, s2: str) -> float:
    """Compute normalized similarity score (0.0 to 1.0) based on edit distance."""
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    dist = compute_levenshtein(s1, s2)
    return max(0.0, 1.0 - (dist / max_len))


class HistoricalMapOCR:
    """Specialized OCR Engine for historical fire insurance maps."""

    def __init__(
        self,
        use_clahe: bool = True,
        multi_orientation: bool = True,
        fuzzy_threshold: float = 0.75,
        confidence_threshold: float = 0.50,
    ):
        self.use_clahe = use_clahe
        self.multi_orientation = multi_orientation
        self.fuzzy_threshold = fuzzy_threshold
        self.confidence_threshold = confidence_threshold

        self.ocr = None
        if RAPIDOCR_AVAILABLE:
            try:
                self.ocr = RapidOCR()
                logger.info("RapidOCR backend initialized for HistoricalMapOCR.")
            except Exception as e:
                logger.warning("Could not initialize RapidOCR: %s", e)

    def enhance_contrast(self, image_bgr: np.ndarray) -> np.ndarray:
        """Enhance faded historical ink contrast using CLAHE in LAB color space."""
        if image_bgr is None or image_bgr.size == 0:
            return image_bgr

        # Convert to CIELAB color space
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel (lightness)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l)

        # Merge channels and convert back
        merged = cv2.merge([enhanced_l, a, b])
        enhanced_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return enhanced_bgr

    def normalize_background(self, image_bgr: np.ndarray, sigma: int = 25) -> np.ndarray:
        """Divide image by smoothed background to remove paper yellowing and vignetting."""
        if image_bgr is None or image_bgr.size == 0:
            return image_bgr
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # Avoid division by zero
        blur = np.where(blur == 0, 1, blur)
        normalized = np.clip((gray.astype(np.float32) / blur.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

    def match_lexicon(self, raw_text: str) -> Optional[Dict[str, Any]]:
        """Fuzzy match text against the ASTM historical hazard taxonomy.
        
        Applies typography normalization, token splitting, and Levenshtein similarity.
        """
        if not raw_text or len(raw_text.strip()) < 2:
            return None

        clean_text = raw_text.strip().upper()
        norm_text = normalize_historical_typography(clean_text)

        tokens = re.findall(r"[A-Z0-9]+", norm_text)
        if not tokens:
            return None

        best_match = None
        best_score = 0.0

        for token in tokens:
            tok_len = len(token)
            for kw, category in KEYWORD_TO_CATEGORY.items():
                kw_len = len(kw)

                # Short words (<= 3 chars, e.g. OIL, GAS, CAP) require exact match
                if kw_len <= 3:
                    if token == kw:
                        score = 1.0
                    else:
                        continue
                elif abs(tok_len - kw_len) <= 2:
                    score = fuzzy_similarity(token, kw)
                else:
                    continue

                if score >= self.fuzzy_threshold and score > best_score:
                    best_score = score
                    best_match = {
                        "matched_keyword": kw,
                        "category": category,
                        "raw_token": token,
                        "similarity_score": round(score, 3),
                        "astm_hazard": f"{category.replace('_', ' ').title()}: {kw}",
                    }
                    if score == 1.0:
                        break

        return best_match

    def rotate_box_to_original(
        self,
        box: List[List[float]],
        rotation_mode: int,
        orig_h: int,
        orig_w: int,
    ) -> List[List[int]]:
        """Map bounding polygon coordinates from rotated image back to original image space.
        
        Args:
            box: 4-point polygon [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
            rotation_mode: ROTATION_NONE (-1), ROTATION_90_CW (0), ROTATION_90_CCW (2)
            orig_h: Height of original image
            orig_w: Width of original image
        """
        if rotation_mode == ROTATION_NONE:
            return [[int(round(pt[0])), int(round(pt[1]))] for pt in box]

        mapped = []
        for pt in box:
            rx, ry = float(pt[0]), float(pt[1])
            if rotation_mode == ROTATION_90_CW:
                # Rotated image had dimensions (orig_w, orig_h)
                # rx was column in rotated, ry was row in rotated
                orig_x = ry
                orig_y = orig_h - 1 - rx
            elif rotation_mode == ROTATION_90_CCW:
                orig_y = rx
                orig_x = orig_w - 1 - ry
            else:
                orig_x, orig_y = rx, ry
            mapped.append([int(round(orig_x)), int(round(orig_y))])

        return mapped

    def scan_patch(
        self,
        image_bgr: np.ndarray,
        try_rotations: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Execute complete historical OCR pipeline with contrast enhancement and rotation.
        
        Returns a list of structured hazard detection dictionaries.
        """
        if self.ocr is None or image_bgr is None or image_bgr.size == 0:
            return []

        should_rotate = self.multi_orientation if try_rotations is None else try_rotations
        h, w = image_bgr.shape[:2]

        # Contrast-enhanced image
        enhanced = self.enhance_contrast(image_bgr) if self.use_clahe else image_bgr

        rotations = [ROTATION_NONE]
        if should_rotate:
            rotations.extend([ROTATION_90_CW, ROTATION_90_CCW])

        all_detections: List[Dict[str, Any]] = []

        for rot in rotations:
            if rot == ROTATION_NONE:
                current_img = enhanced
            else:
                current_img = cv2.rotate(enhanced, rot)

            try:
                ocr_results, _ = self.ocr(current_img)
            except Exception as e:
                logger.debug("OCR error on rotation %d: %s", rot, e)
                ocr_results = None

            if not ocr_results:
                continue

            for item in ocr_results:
                poly, raw_text, ocr_conf = item[0], str(item[1]).strip(), float(item[2])
                if ocr_conf < self.confidence_threshold:
                    continue

                lex_match = self.match_lexicon(raw_text)
                if not lex_match:
                    continue

                # Map coordinates back to 0-degree orientation
                orig_poly = self.rotate_box_to_original(poly, rot, h, w)
                xs = [p[0] for p in orig_poly]
                ys = [p[1] for p in orig_poly]
                min_x = max(0, min(xs))
                min_y = max(0, min(ys))
                box_w = min(w - min_x, max(xs) - min_x)
                box_h = min(h - min_y, max(ys) - min_y)

                # Combined confidence
                combined_conf = round(0.5 * ocr_conf + 0.5 * lex_match["similarity_score"], 3)

                all_detections.append(
                    {
                        "bbox": [min_x, min_y, box_w, box_h],
                        "polygon": orig_poly,
                        "raw_ocr_text": raw_text,
                        "matched_keyword": lex_match["matched_keyword"],
                        "category": lex_match["category"],
                        "similarity_score": lex_match["similarity_score"],
                        "confidence": combined_conf,
                        "rotation_detected": rot,
                        "astm_hazard": lex_match["astm_hazard"],
                    }
                )

        return self.deduplicate_detections(all_detections)

    def deduplicate_detections(
        self,
        detections: List[Dict[str, Any]],
        iou_thresh: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Remove overlapping duplicate text detections using Non-Maximum Suppression."""
        if not detections:
            return []

        # Sort by confidence descending
        sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        keep = []

        for candidate in sorted_dets:
            cx1, cy1, cw, ch = candidate["bbox"]
            cx2, cy2 = cx1 + cw, cy1 + ch
            c_area = cw * ch

            duplicate = False
            for preserved in keep:
                px1, py1, pw, ph = preserved["bbox"]
                px2, py2 = px1 + pw, py1 + ph
                p_area = pw * ph

                # Compute IoU
                ix1 = max(cx1, px1)
                iy1 = max(cy1, py1)
                ix2 = min(cx2, px2)
                iy2 = min(cy2, py2)

                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                inter_area = iw * ih

                if inter_area > 0:
                    union_area = c_area + p_area - inter_area
                    iou = inter_area / union_area if union_area > 0 else 0.0
                    if iou > iou_thresh:
                        duplicate = True
                        break

            if not duplicate:
                keep.append(candidate)

        return keep
