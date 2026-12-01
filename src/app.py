"""Hazard-Scan Web Application Backend (Flask).

Provides interactive REST API and web dashboard for drag-and-drop map scanning,
real-time YOLO/OCR inference, spatial georeferencing, and GIS export.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
import cv2

# Add src to system path
sys.path.insert(0, str(Path(__file__).parent))
from georeferencer import SanbornGeoreferencer
from scan_full_sheet import FullSheetScanner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hazard_app")

APP_DIR = Path(__file__).parent
PROJECT_DIR = APP_DIR.parent
OUTPUTS_DIR = PROJECT_DIR / "data" / "app_outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = OUTPUTS_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024  # Max 150 MB map sheets

SAMPLES = {
    "williamsport-1891-003": {
        "name": "Williamsport, PA (1891 · Sheet 003)",
        "path": PROJECT_DIR / "data" / "samples" / "williamsport_1891" / "1891-003.jpg",
        "west": -77.0250,
        "north": 41.2460,
        "east": -77.0050,
        "south": 41.2320,
        "year": 1891,
    },
    "beaumont-1911-033": {
        "name": "Beaumont, TX (1911 · Sheet 033 Spindletop)",
        "path": PROJECT_DIR / "data" / "samples" / "beaumont_1911" / "txu-sanborn-beaumont-1911-033.jpg",
        "west": -94.1150,
        "north": 30.0950,
        "east": -94.0950,
        "south": 30.0800,
        "year": 1911,
    },
    "ca-stockton-1917-082": {
        "name": "Stockton, CA (1917 · Plate 0082 LoC)",
        "path": PROJECT_DIR / "data" / "samples" / "california_sanborn" / "ca-stockton-1917-plate0082.jpg",
        "west": -121.2925,
        "north": 37.9498,
        "east": -121.2865,
        "south": 37.9435,
        "year": 1917,
    },
    "ca-sanjose-1891-004": {
        "name": "San Jose, CA (1891 · Sheet 41 LoC)",
        "path": PROJECT_DIR / "data" / "samples" / "california_sanborn" / "ca-sanjose-loc-003-4.jpg",
        "west": -121.9015,
        "north": 37.3525,
        "east": -121.8940,
        "south": 37.3475,
        "year": 1891,
    },
    "ca-petaluma-1894-024": {
        "name": "Petaluma, CA (1894 · Sheet 24 LoC)",
        "path": PROJECT_DIR / "data" / "samples" / "california_sanborn" / "ca-petaluma-loc-003-24.jpg",
        "west": -122.6430,
        "north": 38.2345,
        "east": -122.6360,
        "south": 38.2290,
        "year": 1894,
    },
    "williamsport-1891-tile-demo": {
        "name": "Williamsport, PA (1891 · Built-in Demo Tile)",
        "path": PROJECT_DIR / "data" / "dataset" / "images" / "test" / "1891-002_t0000.jpg",
        "west": -77.0180,
        "north": 41.2420,
        "east": -77.0120,
        "south": 41.2380,
        "year": 1891,
    },
}


@app.route("/")
def index():
    """Render main application dashboard."""
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Return available sample historical map sheets."""
    available = []
    for sid, info in SAMPLES.items():
        if info["path"].exists():
            available.append(
                {
                    "id": sid,
                    "name": info["name"],
                    "west": info["west"],
                    "north": info["north"],
                    "east": info["east"],
                    "south": info["south"],
                    "year": info["year"],
                }
            )
    return jsonify(available)


@app.route("/api/scan", methods=["POST"])
def scan_map():
    """Execute end-to-end detection and georeferencing on uploaded or sample image."""
    start_time = time.time()

    sample_id = request.form.get("sample_id", "").strip()
    custom_file = request.files.get("file")

    if sample_id and sample_id in SAMPLES:
        sample_info = SAMPLES[sample_id]
        img_path = sample_info["path"]
        sheet_id = sample_id
        west = float(request.form.get("west", sample_info["west"]))
        north = float(request.form.get("north", sample_info["north"]))
        east = float(request.form.get("east", sample_info["east"]))
        south = float(request.form.get("south", sample_info["south"]))
        year = int(request.form.get("year", sample_info["year"]))
    elif custom_file and custom_file.filename:
        filename = secure_filename(custom_file.filename)
        save_path = UPLOADS_DIR / f"{int(time.time())}_{filename}"
        custom_file.save(str(save_path))
        img_path = save_path
        sheet_id = Path(filename).stem
        west = float(request.form.get("west", -77.0250))
        north = float(request.form.get("north", 41.2460))
        east = float(request.form.get("east", -77.0050))
        south = float(request.form.get("south", 41.2320))
        year = int(request.form.get("year", 1891))
    else:
        return jsonify({"error": "No image file uploaded or sample selected"}), 400

    if not img_path.exists():
        return jsonify({"error": f"Image file not found: {img_path}"}), 404

    # Load image to read dimensions
    img = cv2.imread(str(img_path))
    if img is None:
        return jsonify({"error": "Failed to decode image file"}), 400
    img_h, img_w = img.shape[:2]

    # Initialize georeferencer and scanner
    georef = SanbornGeoreferencer.from_corners(
        image_width=img_w,
        image_height=img_h,
        west=west,
        north=north,
        east=east,
        south=south,
    )

    conf_thresh = float(request.form.get("confidence", 0.40))
    scanner = FullSheetScanner(confidence_threshold=conf_thresh)

    scan_res = scanner.scan_sheet(
        image_path=img_path,
        georeferencer=georef,
        output_dir=OUTPUTS_DIR,
        sheet_id=sheet_id,
        year=year,
    )

    geojson_data = scan_res["geojson_data"]
    features = geojson_data.get("features", [])

    total_tanks = sum(1 for f in features if f["properties"]["class_name"] == "tanque_circular")
    total_labels = sum(1 for f in features if f["properties"]["class_name"] == "rotulo_tanque")

    # Relative paths for web serving
    annotated_filename = Path(scan_res["preview_image"]).name
    geojson_filename = Path(scan_res["geojson_file"]).name
    csv_filename = Path(scan_res["csv_file"]).name

    return jsonify(
        {
            "success": True,
            "sheet_id": sheet_id,
            "dimensions": f"{img_w} x {img_h} px",
            "scan_time_sec": scan_res["scan_time_sec"],
            "total_assets": len(features),
            "total_tanks": total_tanks,
            "total_labels": total_labels,
            "annotated_preview_url": f"/outputs/{annotated_filename}",
            "geojson_url": f"/outputs/{geojson_filename}",
            "csv_url": f"/outputs/{csv_filename}",
            "geojson_data": geojson_data,
            "features_summary": [
                {
                    "id": f["properties"]["id"],
                    "class_name": f["properties"]["class_name"],
                    "confidence": f["properties"]["confidence"],
                    "centroid_lat": f["properties"]["centroid_lat"],
                    "centroid_lon": f["properties"]["centroid_lon"],
                    "astm_status": f["properties"]["astm_e1527_status"],
                    "description": f["properties"]["hazard_description"],
                }
                for f in features
            ],
        }
    )


@app.route("/api/health", methods=["GET"])
def health_check():
    """Healthcheck endpoint for Docker containers and cloud monitoring probes."""
    return jsonify(
        {
            "status": "healthy",
            "service": "hazard-scan-web",
            "version": "2.0.0",
            "timestamp": time.time(),
        }
    )


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    """Serve generated GeoJSON, CSV, and preview images."""
    return send_from_directory(str(OUTPUTS_DIR), filename)


def resolve_bind_config(environ: Dict[str, str] | None = None) -> tuple[str, int]:
    """Resolve host and port honoring cloud PaaS PORT (Render / HF Spaces) and local defaults."""
    import os
    env = os.environ if environ is None else environ
    cloud_port = env.get("PORT")
    port = int(cloud_port or env.get("HAZARD_SCAN_PORT", "5000"))
    default_host = "0.0.0.0" if cloud_port else "127.0.0.1"
    host = env.get("HAZARD_SCAN_HOST", default_host)
    return host, port


if __name__ == "__main__":
    host, port = resolve_bind_config()
    logger.info("Starting Hazard-Scan Web Platform on http://%s:%d", host, port)
    app.run(host=host, port=port, debug=False)
