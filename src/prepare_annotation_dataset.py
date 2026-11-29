"""Prepares annotation tiles (crops) from Sanborn map sheets for CVAT/Label Studio.

Slices large historical map sheets into normalized tiles (512x512 / 640x640 px),
filters out blank margins, scores tiles by feature interest (edges, circles, text),
and exports the top N calibration crops with spatial provenance metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_dataset")


class AnnotationTiler:
    def __init__(
        self,
        tile_size: int = 512,
        overlap: float = 0.28,
        min_std_dev: float = 16.0,
    ):
        self.tile_size = tile_size
        self.step_size = int(tile_size * (1.0 - overlap))
        self.min_std_dev = min_std_dev

    def score_tile(self, tile_gray: np.ndarray) -> float:
        """Calculate interest score based on edge density and circularity potential."""
        std_dev = float(np.std(tile_gray))
        if std_dev < self.min_std_dev:
            # Flat or blank paper margin
            return 0.0

        # Edge complexity via Canny
        edges = cv2.Canny(tile_gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / edges.size

        # Quick Hough check for circular geometry
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(tile_gray, (5, 5), 1.5),
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=35,
            param1=60,
            param2=45,
            minRadius=15,
            maxRadius=int(self.tile_size * 0.45),
        )
        circle_bonus = float(len(circles[0])) * 5.0 if circles is not None else 0.0

        return round(std_dev + (edge_density * 250.0) + circle_bonus, 2)

    def extract_tiles_from_sheet(
        self,
        image_path: Path,
        sheet_id: str,
    ) -> List[Dict[str, Any]]:
        img = cv2.imread(str(image_path))
        if img is None:
            logger.warning("Could not read image: %s", image_path)
            return []

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tiles = []

        tile_idx = 0
        for y in range(0, h - self.tile_size + 1, self.step_size):
            for x in range(0, w - self.tile_size + 1, self.step_size):
                crop = img[y : y + self.tile_size, x : x + self.tile_size]
                crop_gray = gray[y : y + self.tile_size, x : x + self.tile_size]

                score = self.score_tile(crop_gray)
                if score > 0:
                    tiles.append({
                        "sheet_id": sheet_id,
                        "tile_id": f"{sheet_id}_t{tile_idx:04d}",
                        "x": x,
                        "y": y,
                        "width": self.tile_size,
                        "height": self.tile_size,
                        "score": score,
                        "image_crop": crop,
                    })
                    tile_idx += 1

        return tiles

    def generate_calibration_dataset(
        self,
        input_dir: Path,
        output_dir: Path,
        target_count: int = 300,
    ) -> List[Dict[str, Any]]:
        output_dir = Path(output_dir)
        crops_dir = output_dir / "raw_crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            [p for p in Path(input_dir).glob("*.jpg")] + [p for p in Path(input_dir).glob("*.png")]
        )
        logger.info("Found %d map sheets in %s", len(image_files), input_dir)

        all_tiles: List[Dict[str, Any]] = []
        for idx, img_p in enumerate(image_files):
            logger.info("[%d/%d] Tiling sheet %s...", idx + 1, len(image_files), img_p.name)
            sheet_tiles = self.extract_tiles_from_sheet(img_p, sheet_id=img_p.stem)
            all_tiles.extend(sheet_tiles)

        logger.info("Extracted %d valid candidate tiles across all sheets", len(all_tiles))

        # Sort by interest score descending
        all_tiles.sort(key=lambda t: t["score"], reverse=True)
        selected_tiles = all_tiles[:target_count]

        manifest_entries = []
        for t in selected_tiles:
            crop_name = f"{t['tile_id']}.jpg"
            crop_dest = crops_dir / crop_name
            cv2.imwrite(str(crop_dest), t["image_crop"], [cv2.IMWRITE_JPEG_QUALITY, 95])

            manifest_entries.append({
                "tile_id": t["tile_id"],
                "filename": crop_name,
                "parent_sheet": t["sheet_id"],
                "bbox_in_sheet": [t["x"], t["y"], t["width"], t["height"]],
                "interest_score": t["score"],
            })

        # Save JSON manifest
        manifest_path = output_dir / "calibration_dataset_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_crops": len(manifest_entries),
                    "tile_dimensions": {"width": self.tile_size, "height": self.tile_size},
                    "source_directory": str(input_dir),
                    "tiles": manifest_entries,
                },
                f,
                indent=2,
            )

        # Save CSV manifest for tabular tracking
        csv_path = output_dir / "calibration_dataset_manifest.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["tile_id", "filename", "parent_sheet", "interest_score", "bbox_in_sheet"],
            )
            writer.writeheader()
            for row in manifest_entries:
                writer.writerow({
                    "tile_id": row["tile_id"],
                    "filename": row["filename"],
                    "parent_sheet": row["parent_sheet"],
                    "interest_score": row["interest_score"],
                    "bbox_in_sheet": str(row["bbox_in_sheet"]),
                })

        logger.info(
            "Successfully generated %d calibration crops in %s",
            len(manifest_entries),
            crops_dir,
        )
        return manifest_entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate annotation tiles from Sanborn maps")
    parser.add_argument("--input-dir", type=Path, default=Path("data/samples/williamsport_1891"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--tile-size", type=int, default=640)
    args = parser.parse_args()

    tiler = AnnotationTiler(tile_size=args.tile_size)
    tiler.generate_calibration_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_count=args.count,
    )
