"""Library of Congress (LoC) Sanborn Maps Client.

Fetches volume metadata and sheet images using LoC REST and IIIF APIs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("loc_client")

LOC_BASE_URL = "https://www.loc.gov"
SANBORN_SEARCH_URL = f"{LOC_BASE_URL}/collections/sanborn-maps/"


class SanbornLoCClient:
    """Client for discovering and downloading Sanborn maps from the Library of Congress."""

    def __init__(self, data_dir: Path, timeout: float = 30.0):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(
            timeout=timeout,
            headers={
                "User-Agent": "SanbornHazardResearch/0.1 (Research spike; contact: raulcaminerop@gmail.com)"
            },
            follow_redirects=True,
        )

    def search_city(self, city: str, state: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search Sanborn collections for a specific city and state."""
        query = f"{city} {state}"
        params = {
            "q": query,
            "fo": "json",
            "c": limit,
            "fa": "partof:sanborn map company",
        }
        logger.info("Searching LoC for '%s'...", query)
        resp = self.client.get(SANBORN_SEARCH_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        logger.info("Found %d search results for '%s'", len(results), query)
        return results

    def get_item_manifest(self, item_url: str) -> Dict[str, Any]:
        """Fetch item metadata and sheet manifests."""
        url = item_url.rstrip("/") + "/?fo=json"
        logger.info("Fetching item metadata from %s", url)
        resp = self.client.get(url)
        resp.raise_for_status()
        return resp.json()

    def get_sheet_image_urls(self, item_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """Extract high-resolution image URLs for each sheet in the item."""
        sheets = []
        resources = item_data.get("resources", [])
        for res in resources:
            files_list = res.get("files", [])
            for sheet_idx, file_group in enumerate(files_list):
                sheet_info = {"sheet_index": sheet_idx + 1}
                # Find available formats: jpg, tiff, iiif
                for file_variant in file_group:
                    url = file_variant.get("url", "")
                    mimetype = file_variant.get("mimetype", "")
                    if "image/jpeg" in mimetype:
                        sheet_info["jpg"] = url
                    elif "image/tiff" in mimetype:
                        sheet_info["tiff"] = url
                    elif "iiif" in url:
                        sheet_info["iiif"] = url
                
                # If direct link is in url
                if "url" in file_group and isinstance(file_group, dict):
                    sheet_info["url"] = file_group["url"]
                
                if "jpg" in sheet_info or "tiff" in sheet_info or "url" in sheet_info:
                    sheets.append(sheet_info)
        return sheets

    def download_image(self, url: str, dest_path: Path) -> Path:
        """Download an image from LoC to a destination path."""
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists() and dest_path.stat().st_size > 0:
            logger.info("File already exists: %s", dest_path)
            return dest_path

        logger.info("Downloading image to %s...", dest_path)
        with self.client.stream("GET", url) as stream:
            stream.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in stream.iter_bytes(chunk_size=1024 * 64):
                    f.write(chunk)
        logger.info("Download completed: %s (%d bytes)", dest_path, dest_path.stat().st_size)
        return dest_path
