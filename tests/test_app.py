"""Unit tests for Hazard-Scan Web Application (Flask)."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from app import app, resolve_bind_config


class TestWebApp(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_index_route(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Hazard-Scan", res.data)
        self.assertIn(b"ASTM E1527-21", res.data)

    def test_samples_endpoint(self):
        res = self.client.get("/api/samples")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 1)
        # Check sample schema
        sample = data[0]
        self.assertIn("id", sample)
        self.assertIn("name", sample)
        self.assertIn("west", sample)
        self.assertIn("north", sample)

    def test_scan_no_input_error(self):
        res = self.client.post("/api/scan", data={})
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "hazard-scan-web")
        self.assertIn("version", data)

    def test_resolve_bind_config_cloud_and_local(self):
        # Local default
        self.assertEqual(resolve_bind_config({}), ("127.0.0.1", 5000))
        # Cloud PaaS (Render / HF Spaces)
        self.assertEqual(resolve_bind_config({"PORT": "7860"}), ("0.0.0.0", 7860))
        self.assertEqual(resolve_bind_config({"PORT": "10000"}), ("0.0.0.0", 10000))
        # Explicit host override
        self.assertEqual(
            resolve_bind_config({"HAZARD_SCAN_HOST": "0.0.0.0", "HAZARD_SCAN_PORT": "8080"}),
            ("0.0.0.0", 8080),
        )


if __name__ == "__main__":
    unittest.main()
