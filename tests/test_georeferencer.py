"""Unit test suite for Spatial Georeferencer and GIS Export Engine."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from georeferencer import SanbornGeoreferencer


class TestSanbornGeoreferencer(unittest.TestCase):
    def test_from_corners_transform(self):
        width = 6000
        height = 8000
        west = -77.0200
        north = 41.2500
        east = -77.0000
        south = 41.2300

        geo = SanbornGeoreferencer.from_corners(
            image_width=width,
            image_height=height,
            west=west,
            north=north,
            east=east,
            south=south,
        )

        # Top-Left corner (0, 0) -> (west, north)
        lon, lat = geo.pixel_to_geo(0, 0)
        self.assertAlmostEqual(lon, west, places=6)
        self.assertAlmostEqual(lat, north, places=6)

        # Bottom-Right corner (width, height) -> (east, south)
        lon, lat = geo.pixel_to_geo(width, height)
        self.assertAlmostEqual(lon, east, places=6)
        self.assertAlmostEqual(lat, south, places=6)

        # Center (width / 2, height / 2)
        lon, lat = geo.pixel_to_geo(width / 2.0, height / 2.0)
        self.assertAlmostEqual(lon, (west + east) / 2.0, places=6)
        self.assertAlmostEqual(lat, (north + south) / 2.0, places=6)

    def test_from_gcps_fit(self):
        gcps = [
            (0.0, 0.0, -77.0, 41.2),
            (1000.0, 0.0, -76.99, 41.2),
            (0.0, 1000.0, -77.0, 41.19),
            (1000.0, 1000.0, -76.99, 41.19),
        ]

        geo = SanbornGeoreferencer.from_gcps(gcps)
        self.assertLess(geo.rmse_meters, 0.1)

        lon, lat = geo.pixel_to_geo(500.0, 500.0)
        self.assertAlmostEqual(lon, -76.995, places=5)
        self.assertAlmostEqual(lat, 41.195, places=5)

    def test_from_gcps_insufficient_points(self):
        gcps = [(0.0, 0.0, -77.0, 41.2), (100.0, 100.0, -76.9, 41.1)]
        with self.assertRaises(ValueError):
            SanbornGeoreferencer.from_gcps(gcps)

    def test_bbox_to_polygon_geo(self):
        geo = SanbornGeoreferencer.from_corners(
            image_width=1000,
            image_height=1000,
            west=-77.0,
            north=41.2,
            east=-76.9,
            south=41.1,
        )

        poly = geo.bbox_to_polygon_geo(100, 100, 200, 200)
        self.assertEqual(len(poly), 5)  # Closed ring: TL, TR, BR, BL, TL
        self.assertEqual(poly[0], poly[-1])  # RFC 7946 closed linear ring

    def test_georeference_detections_rfc7946(self):
        geo = SanbornGeoreferencer.from_corners(
            image_width=1000,
            image_height=1000,
            west=-77.0,
            north=41.2,
            east=-76.9,
            south=41.1,
        )

        mock_detections = [
            {
                "bbox": [250, 300, 80, 80],
                "class_name": "tanque_circular",
                "confidence": 0.942,
            },
            {
                "bbox": [260, 390, 60, 30],
                "class_name": "rotulo_tanque",
                "confidence": 0.885,
            },
        ]

        # Test Polygon Mode
        geojson_poly = geo.georeference_detections(
            mock_detections, parent_sheet="1891-003", year=1891
        )
        self.assertEqual(geojson_poly["type"], "FeatureCollection")
        self.assertEqual(len(geojson_poly["features"]), 2)

        tank_feat = geojson_poly["features"][0]
        self.assertEqual(tank_feat["geometry"]["type"], "Polygon")
        self.assertIn("High Risk: Historical Recognized Environmental Condition", tank_feat["properties"]["astm_e1527_status"])
        self.assertEqual(tank_feat["properties"]["class_name"], "tanque_circular")
        self.assertEqual(tank_feat["properties"]["confidence"], 0.942)

        label_feat = geojson_poly["features"][1]
        self.assertIn("Corroborating Evidence", label_feat["properties"]["astm_e1527_status"])

        # Test Point Mode
        geojson_point = geo.georeference_detections(
            mock_detections, parent_sheet="1891-003", year=1891, geometry_mode="Point"
        )
        self.assertEqual(geojson_point["features"][0]["geometry"]["type"], "Point")
        self.assertEqual(len(geojson_point["features"][0]["geometry"]["coordinates"]), 2)

        # Test File Exports
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_geojson = tmp_path / "hazards.geojson"
            geo.export_geojson(geojson_poly, out_geojson)
            self.assertTrue(out_geojson.exists())
            loaded = json.loads(out_geojson.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["features"]), 2)

            out_csv = tmp_path / "hazards.csv"
            geo.export_csv(geojson_poly, out_csv)
            self.assertTrue(out_csv.exists())
            csv_lines = out_csv.read_text(encoding="utf-8").strip().split("\n")
            self.assertEqual(len(csv_lines), 3)  # Header + 2 rows


if __name__ == "__main__":
    unittest.main()
