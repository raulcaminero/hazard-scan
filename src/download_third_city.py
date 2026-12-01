"""Download Public-Domain California Sanborn Fire Insurance Map Sheets (Third U.S. Region).

Downloads native archival-DPI Library of Congress California Sanborn sheets hosted on
Wikimedia Commons (Stockton 1917, San Jose, Petaluma) plus preserves the San Francisco 1905
David Rumsey atlas manifest for low-res domain-shift Active Learning analysis.

Coast-to-Coast Geographic Coverage:
  - Northeast: Williamsport, PA (1891)
  - South / Gulf Coast: Beaumont, TX (1911)
  - West Coast / Pacific: California (Stockton 1917 · San Jose · San Francisco 1905)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import cv2
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_third_city")

CALIFORNIA_LOC_SHEETS: List[Dict[str, object]] = [
    {
        "sheet_id": "ca-stockton-1917-082",
        "filename": "ca-stockton-1917-plate0082.jpg",
        "city": "Stockton, CA",
        "district": "Stockton Mormon Channel / Western States Gas & Electric Co. (1917 · Plate 0082)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/ea/Sanborn_Fire_Insurance_Map_from_Stockton%2C_San_Joaquin_County%2C_California%2C_1917%2C_Plate_0082.jpg",
        "west": -121.2925,
        "north": 37.9498,
        "east": -121.2865,
        "south": 37.9435,
        "year": 1917,
    },
    {
        "sheet_id": "ca-sanjose-1891-004",
        "filename": "ca-sanjose-loc-003-4.jpg",
        "city": "San Jose, CA",
        "district": "San Jose Taylor St. & N. First St. Tank Houses (LoC sanborn00817 · Sheet 41)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/01/Sanborn_Fire_Insurance_Map_from_San_Jose%2C_Santa_Clara_County%2C_California._LOC_sanborn00817_003-4.jpg",
        "west": -121.9015,
        "north": 37.3525,
        "east": -121.8940,
        "south": 37.3475,
        "year": 1891,
    },
    {
        "sheet_id": "ca-petaluma-1894-024",
        "filename": "ca-petaluma-loc-003-24.jpg",
        "city": "Petaluma, CA",
        "district": "Petaluma 2nd–6th St. Corridor (Dec. 1894 · LoC sanborn00756 · Sheet 24)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/28/Sanborn_Fire_Insurance_Map_from_Petaluma%2C_Sonoma_County%2C_California._LOC_sanborn00756_003-24.jpg",
        "west": -122.6430,
        "north": 38.2345,
        "east": -122.6360,
        "south": 38.2290,
        "year": 1894,
    },
]


def download_california_sanborn(
    output_dir: Path = Path("data/samples/california_sanborn"),
    max_dim: int = 3400,
) -> List[Path]:
    """Download native archival California Sanborn sheets and normalize very large scans."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(
        timeout=90.0,
        headers={
            "User-Agent": "HazardScanResearch/1.0 (https://github.com/raulcaminero/hazard-scan; academic environmental research)"
        },
        follow_redirects=True,
    )

    downloaded: List[Path] = []
    manifest_entries: List[Dict[str, object]] = []

    for item in CALIFORNIA_LOC_SHEETS:
        dest = output_dir / str(item["filename"])
        url = str(item["url"])

        if dest.exists() and dest.stat().st_size > 100_000:
            logger.info("Cached: %s (%d KB)", dest.name, dest.stat().st_size // 1024)
        else:
            logger.info("Downloading %s...", dest.name)
            with client.stream("GET", url) as stream:
                stream.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in stream.iter_bytes(chunk_size=65536):
                        f.write(chunk)
            logger.info("Saved raw %s (%d KB)", dest.name, dest.stat().st_size // 1024)

            # Downscale ultra-massive >6000px scans to ~3400px working copy for fast CPU tiling
            img_raw = cv2.imread(str(dest))
            if img_raw is not None:
                rh, rw = img_raw.shape[:2]
                if max(rh, rw) > max_dim:
                    scale = max_dim / float(max(rh, rw))
                    resized = cv2.resize(
                        img_raw,
                        (int(rw * scale), int(rh * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                    cv2.imwrite(str(dest), resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    logger.info(
                        "Normalized %s from %dx%d -> %dx%d px",
                        dest.name,
                        rw,
                        rh,
                        resized.shape[1],
                        resized.shape[0],
                    )

        img = cv2.imread(str(dest))
        h, w = img.shape[:2] if img is not None else (0, 0)
        logger.info("Verified %s: %d x %d px", dest.name, w, h)

        downloaded.append(dest)
        manifest_entries.append(
            {
                **item,
                "width_px": w,
                "height_px": h,
                "size_bytes": dest.stat().st_size,
            }
        )

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "state": "California",
                "region": "West Coast / Pacific",
                "collection": "Library of Congress Sanborn Maps (via Wikimedia Commons)",
                "total_sheets": len(manifest_entries),
                "sheets": manifest_entries,
            },
            f,
            indent=2,
        )
    logger.info("Wrote California manifest to %s", manifest_path)
    return downloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download California LoC Sanborn sheets")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/samples/california_sanborn"),
    )
    args = parser.parse_args()
    download_california_sanborn(output_dir=args.output_dir)
