"""Spatial Georeferencing Engine for Historical Sanborn Hazard Detections.

Transforms detected pixel bounding boxes [x, y, w, h] from 19th-century Sanborn maps
into real-world geographic coordinates (WGS84 / EPSG:4326) and generates standardized
GeoJSON FeatureCollections and GIS-compatible datasets for Phase I ESA / ASTM E1527-21 audits.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("georeferencer")


class SanbornGeoreferencer:
    """Computes affine coordinate transformations from map pixel space to WGS84 geographic space."""

    def __init__(self, affine_matrix: np.ndarray, rmse_meters: float = 0.0):
        """Initialize with a 2x3 affine transformation matrix [[a, b, c], [d, e, f]].

        lon = a * x + b * y + c
        lat = d * x + e * y + f
        """
        assert affine_matrix.shape == (2, 3), "Affine matrix must be shape (2, 3)"
        self.affine_matrix = affine_matrix
        self.rmse_meters = rmse_meters

    @classmethod
    def from_corners(
        cls,
        image_width: int,
        image_height: int,
        west: float,
        north: float,
        east: float,
        south: float,
    ) -> SanbornGeoreferencer:
        """Create georeferencer from bounding envelope corners.

        Args:
            image_width: Map sheet width in pixels.
            image_height: Map sheet height in pixels.
            west: Longitude of western border (e.g. -77.0123).
            north: Latitude of northern border (e.g. 41.2456).
            east: Longitude of eastern border (e.g. -76.9980).
            south: Latitude of southern border (e.g. 41.2310).
        """
        assert image_width > 0 and image_height > 0, "Dimensions must be positive"
        assert east > west, "East must be greater than West longitude"
        assert north > south, "North must be greater than South latitude"

        a = (east - west) / float(image_width)
        b = 0.0
        c = west

        d = 0.0
        e = (south - north) / float(image_height)  # Note: pixel y goes down, lat goes down
        f = north

        matrix = np.array([[a, b, c], [d, e, f]], dtype=np.float64)
        return cls(matrix, rmse_meters=0.0)

    @classmethod
    def from_gcps(cls, gcps: List[Tuple[float, float, float, float]]) -> SanbornGeoreferencer:
        """Fit an affine transformation using Ground Control Points (GCPs) via Least Squares.

        Args:
            gcps: List of tuples (pixel_x, pixel_y, lon, lat). Minimum 3 points required.
        """
        if len(gcps) < 3:
            raise ValueError(f"At least 3 GCPs required for affine fit; got {len(gcps)}")

        # Construct system: [x, y, 1] * [a, b, c].T = lon
        #                   [x, y, 1] * [d, e, f].T = lat
        A = np.array([[p[0], p[1], 1.0] for p in gcps], dtype=np.float64)
        Lons = np.array([p[2] for p in gcps], dtype=np.float64)
        Lats = np.array([p[3] for p in gcps], dtype=np.float64)

        coeffs_lon, residuals_lon, _, _ = np.linalg.lstsq(A, Lons, rcond=None)
        coeffs_lat, residuals_lat, _, _ = np.linalg.lstsq(A, Lats, rcond=None)

        matrix = np.vstack([coeffs_lon, coeffs_lat])

        # Compute RMSE in approx meters (1 deg lat ~ 111,139 meters)
        preds_lon = A @ coeffs_lon
        preds_lat = A @ coeffs_lat
        diff_lon_deg = preds_lon - Lons
        diff_lat_deg = preds_lat - Lats

        mean_lat_rad = math.radians(float(np.mean(Lats)))
        meters_per_deg_lon = 111139.0 * math.cos(mean_lat_rad)
        meters_per_deg_lat = 111139.0

        errors_meters = np.sqrt(
            (diff_lon_deg * meters_per_deg_lon) ** 2 + (diff_lat_deg * meters_per_deg_lat) ** 2
        )
        rmse_meters = float(np.sqrt(np.mean(errors_meters**2)))

        logger.info(
            "Affine GCP fit converged with %d control points (RMSE = %.2f meters)",
            len(gcps),
            rmse_meters,
        )
        return cls(matrix, rmse_meters=rmse_meters)

    def pixel_to_geo(self, x: float, y: float) -> Tuple[float, float]:
        """Convert pixel coordinates (x, y) to geographic (longitude, latitude)."""
        vec = np.array([x, y, 1.0], dtype=np.float64)
        lon = float(self.affine_matrix[0] @ vec)
        lat = float(self.affine_matrix[1] @ vec)
        return lon, lat

    def bbox_to_polygon_geo(
        self, x: float, y: float, w: float, h: float
    ) -> List[List[float]]:
        """Convert bounding box [x, y, w, h] to GeoJSON closed polygon coordinates [lon, lat]."""
        # Corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left, closed Top-Left
        corners = [
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h),
            (x, y),
        ]
        geo_corners = [list(self.pixel_to_geo(cx, cy)) for cx, cy in corners]
        return geo_corners

    def bbox_to_centroid_geo(
        self, x: float, y: float, w: float, h: float
    ) -> Tuple[float, float]:
        """Compute the centroid of a bounding box in (lon, lat)."""
        cx = x + w / 2.0
        cy = y + h / 2.0
        return self.pixel_to_geo(cx, cy)

    def georeference_detections(
        self,
        detections: List[Dict[str, Any]],
        parent_sheet: str = "Unknown",
        year: int = 1891,
        geometry_mode: str = "Polygon",
    ) -> Dict[str, Any]:
        """Transform raw detection dictionaries into an RFC 7946 GeoJSON FeatureCollection.

        Args:
            detections: List of dicts with keys: 'bbox' [x, y, w, h], 'class_name', 'confidence'.
            parent_sheet: Name or ID of parent Sanborn sheet.
            year: Historical year of the map.
            geometry_mode: 'Polygon' (bounding envelope) or 'Point' (centroid).
        """
        features: List[Dict[str, Any]] = []

        for idx, det in enumerate(detections):
            bbox = det["bbox"]
            x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            class_name = det.get("class_name", "tanque_circular")
            confidence = float(det.get("confidence", 1.0))

            # Environmental risk tagging under ASTM E1527-21
            if class_name == "tanque_circular":
                hrec_status = "High Risk: Historical Recognized Environmental Condition (HREC)"
                hazard_desc = "Aboveground or Underground Bulk Storage Tank (Petroleum/Solvent)"
            elif class_name == "rotulo_tanque":
                hrec_status = "Corroborating Evidence: Cartographic Hazard Label"
                hazard_desc = "Historical Chemical or Fuel Label"
            else:
                hrec_status = "Potential Environmental Liability"
                hazard_desc = "Historical Industrial Feature"

            centroid_lon, centroid_lat = self.bbox_to_centroid_geo(x, y, w, h)

            if geometry_mode == "Point":
                geom = {
                    "type": "Point",
                    "coordinates": [round(centroid_lon, 7), round(centroid_lat, 7)],
                }
            else:
                poly_coords = self.bbox_to_polygon_geo(x, y, w, h)
                geom = {
                    "type": "Polygon",
                    "coordinates": [
                        [[round(pt[0], 7), round(pt[1], 7)] for pt in poly_coords]
                    ],
                }

            properties = {
                "id": f"hazard_{parent_sheet}_{idx:04d}",
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "parent_sheet": parent_sheet,
                "historical_year": year,
                "astm_e1527_status": hrec_status,
                "hazard_description": det.get("description", hazard_desc),
                "hazard_category": det.get("category", "unclassified"),
                "ocr_text": det.get("ocr_text", ""),
                "hazard_keyword": det.get("hazard_keyword", ""),
                "pixel_bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                "centroid_lon": round(centroid_lon, 7),
                "centroid_lat": round(centroid_lat, 7),
                "rmse_meters": round(self.rmse_meters, 2),
            }

            features.append(
                {
                    "type": "Feature",
                    "geometry": geom,
                    "properties": properties,
                }
            )

        geojson_doc = {
            "type": "FeatureCollection",
            "crs": {
                "type": "name",
                "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
            },
            "features": features,
        }
        return geojson_doc

    def export_geojson(self, geojson_doc: Dict[str, Any], output_path: Path) -> Path:
        """Save GeoJSON dictionary to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(geojson_doc, f, indent=2)
        logger.info("Saved GeoJSON with %d features to %s", len(geojson_doc["features"]), output_path)
        return output_path

    def export_csv(self, geojson_doc: Dict[str, Any], output_path: Path) -> Path:
        """Export tabular summary CSV for GIS attribute tables and spreadsheet review."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        headers = [
            "id",
            "class_name",
            "confidence",
            "centroid_lat",
            "centroid_lon",
            "parent_sheet",
            "historical_year",
            "astm_e1527_status",
            "hazard_description",
            "rmse_meters",
        ]

        rows = [",".join(headers)]
        for feat in geojson_doc["features"]:
            p = feat["properties"]
            row = [
                str(p["id"]),
                str(p["class_name"]),
                str(p["confidence"]),
                str(p["centroid_lat"]),
                str(p["centroid_lon"]),
                str(p["parent_sheet"]),
                str(p["historical_year"]),
                f'"{p["astm_e1527_status"]}"',
                f'"{p["hazard_description"]}"',
                str(p["rmse_meters"]),
            ]
            rows.append(",".join(row))

        output_path.write_text("\n".join(rows), encoding="utf-8")
        logger.info("Exported tabular GIS CSV to %s", output_path)
        return output_path


def main():
    parser = argparse.ArgumentParser(description="Georeference Sanborn hazard detections to GIS/GeoJSON")
    parser.add_argument("--detections", type=Path, required=True, help="JSON file with detections")
    parser.add_argument("--width", type=int, default=6000, help="Sheet pixel width")
    parser.add_argument("--height", type=int, default=8000, help="Sheet pixel height")
    parser.add_argument("--west", type=float, required=True, help="West longitude")
    parser.add_argument("--north", type=float, required=True, help="North latitude")
    parser.add_argument("--east", type=float, required=True, help="East longitude")
    parser.add_argument("--south", type=float, required=True, help="South latitude")
    parser.add_argument("--sheet", type=str, default="Sanborn-1891", help="Sheet name")
    parser.add_argument("--output", type=Path, default=Path("data/gis/sanborn_hazards.geojson"))
    args = parser.parse_args()

    geo = SanbornGeoreferencer.from_corners(
        image_width=args.width,
        image_height=args.height,
        west=args.west,
        north=args.north,
        east=args.east,
        south=args.south,
    )

    with open(args.detections, "r", encoding="utf-8") as f:
        dets = json.load(f)

    geojson_res = geo.georeference_detections(dets, parent_sheet=args.sheet)
    geo.export_geojson(geojson_res, args.output)
    csv_path = args.output.with_suffix(".csv")
    geo.export_csv(geojson_res, csv_path)


if __name__ == "__main__":
    main()
