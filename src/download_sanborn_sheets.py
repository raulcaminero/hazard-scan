"""Download Sanborn Map sheets from the Library of Congress for Fase 0 spike."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_sanborn")

HEADERS = {
    "User-Agent": "SanbornHazardResearch/0.1 (Research spike; contact: raulcaminerop@gmail.com)"
}


def search_and_download_volume_sheets(
    query: str,
    output_dir: Path,
    max_sheets: int = 20,
    prefer_highres: bool = True,
) -> list[Path]:
    """Search for Sanborn map volume and download sheet images."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(timeout=45.0, headers=HEADERS, follow_redirects=True)

    # 1. Search LoC Sanborn collection
    search_url = "https://www.loc.gov/collections/sanborn-maps/"
    params = {
        "q": query,
        "fo": "json",
        "fa": "partof:sanborn map company",
        "c": 5,
    }
    logger.info("Querying LoC Sanborn Collection for '%s'...", query)
    res = client.get(search_url, params=params)
    res.raise_for_status()
    search_data = res.json()

    results = search_data.get("results", [])
    if not results:
        raise ValueError(f"No Sanborn maps found for query: {query}")

    # Pick the most relevant item
    target_item = None
    for item in results:
        title = item.get("title", "")
        item_id = item.get("id", "")
        logger.info("Found item: %s (%s)", title, item_id)
        if "sanborn" in title.lower() or "map" in title.lower():
            target_item = item
            break
    if not target_item:
        target_item = results[0]

    item_url = target_item.get("id") or target_item.get("url")
    item_json_url = item_url.rstrip("/") + "/?fo=json"
    logger.info("Fetching item manifest from %s", item_json_url)

    manifest_res = client.get(item_json_url)
    manifest_res.raise_for_status()
    manifest = manifest_res.json()

    # Extract sheets
    resources = manifest.get("resources", [])
    sheet_urls: list[tuple[int, str, str]] = []  # (index, url, extension)

    for resource in resources:
        files = resource.get("files", [])
        for sheet_idx, file_group in enumerate(files):
            # file_group contains variants of the same sheet (gif thumbnail, small jpg, large jpg, tiff)
            # Find the best quality jpeg or tiff
            best_url = None
            best_ext = "jpg"

            # Prefer large JPEG if available, or full image
            for variant in file_group:
                mimetype = variant.get("mimetype", "")
                url = variant.get("url", "")
                if "image/jpeg" in mimetype:
                    # LoC typically provides 150px, 300px, 500px, or full /pct:100 or .jpg
                    best_url = url
                    best_ext = "jpg"
                elif prefer_highres and "image/tiff" in mimetype:
                    best_url = url
                    best_ext = "tif"

            # Fallback if structure is different
            if not best_url and file_group:
                first = file_group[0]
                if isinstance(first, dict):
                    best_url = first.get("url")

            if best_url:
                sheet_urls.append((sheet_idx + 1, best_url, best_ext))

    logger.info("Found %d sheet images in manifest", len(sheet_urls))
    to_download = sheet_urls[:max_sheets]

    downloaded_paths = []
    metadata_records = []

    for idx, url, ext in to_download:
        filename = f"sheet_{idx:03d}.{ext}"
        dest = output_dir / filename
        metadata_records.append({"sheet_index": idx, "filename": filename, "source_url": url})

        if dest.exists() and dest.stat().st_size > 10000:
            logger.info("Sheet %d already downloaded: %s", idx, dest.name)
            downloaded_paths.append(dest)
            continue

        logger.info("Downloading sheet %d/%d from %s -> %s", idx, len(to_download), url, filename)
        try:
            with client.stream("GET", url) as stream:
                stream.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in stream.iter_bytes(chunk_size=1024 * 64):
                        f.write(chunk)
            logger.info("Saved %s (%d KB)", filename, dest.stat().st_size // 1024)
            downloaded_paths.append(dest)
        except Exception as e:
            logger.error("Failed to download sheet %d: %s", idx, e)

    # Save manifest summary
    with open(output_dir / "sheets_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "item_title": target_item.get("title"),
                "item_url": item_url,
                "sheets": metadata_records,
            },
            f,
            indent=2,
        )

    return downloaded_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Sanborn map sheets from LoC")
    parser.add_argument("--query", type=str, default="Beaumont Texas 1911 sanborn", help="Search query")
    parser.add_argument("--output-dir", type=Path, default=Path("data/samples/beaumont_1911"))
    parser.add_argument("--count", type=int, default=20, help="Number of sheets")
    args = parser.parse_args()

    download_paths = search_and_download_volume_sheets(
        query=args.query, output_dir=args.output_dir, max_sheets=args.count
    )
    print(f"Downloaded {len(download_paths)} sheets to {args.output_dir}")
