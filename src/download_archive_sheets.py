"""Download 20 Sanborn map sheets from Internet Archive for Fase 0 spike."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_archive")


def download_sanborn_williamsport(
    output_dir: Path = Path("data/samples/williamsport_1891"),
    count: int = 20,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(
        timeout=60.0,
        headers={"User-Agent": "SanbornHazardResearch/0.1 (Research spike)"},
        follow_redirects=True,
    )

    base_url = "https://archive.org/download/sanborn-fire-insurance-map-williamsport-1891"
    downloaded = []
    metadata = []

    # Sheet numbers 2 through count+1 (sheet 1 is typically title/index page)
    sheet_indices = list(range(2, count + 2))

    logger.info("Starting download of %d Sanborn sheets from Williamsport 1891...", len(sheet_indices))

    for idx in sheet_indices:
        filename = f"1891-{idx:03d}.jpg"
        url = f"{base_url}/{filename}"
        dest = output_dir / filename

        if dest.exists() and dest.stat().st_size > 50000:
            logger.info("Already downloaded: %s (%d KB)", filename, dest.stat().st_size // 1024)
            downloaded.append(dest)
            metadata.append({"sheet": idx, "filename": filename, "status": "cached"})
            continue

        logger.info("Downloading sheet %d (%s)...", idx, url)
        try:
            with client.stream("GET", url) as stream:
                stream.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in stream.iter_bytes(chunk_size=1024 * 64):
                        f.write(chunk)
            logger.info("Saved %s (%d KB)", filename, dest.stat().st_size // 1024)
            downloaded.append(dest)
            metadata.append({"sheet": idx, "filename": filename, "status": "downloaded"})
        except Exception as e:
            logger.error("Error downloading sheet %d: %s", idx, e)

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "city": "Williamsport, PA",
                "year": 1891,
                "source": base_url,
                "total_sheets": len(downloaded),
                "sheets": metadata,
            },
            f,
            indent=2,
        )

    logger.info("Successfully acquired %d Sanborn sheets.", len(downloaded))
    return downloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Sanborn sheets from Internet Archive")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("data/samples/williamsport_1891"))
    args = parser.parse_args()

    download_sanborn_williamsport(output_dir=args.output_dir, count=args.count)
