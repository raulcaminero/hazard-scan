"""Multi-City Zero-Shot Validation & Interactive 3-City GIS Map Builder (Fase 3).

Scans newly ingested San Francisco, CA (1905) Sanborn sheets using the hybrid
FullSheetScanner (Hough + Fase 2 HistoricalMapOCR + Spatial Georeferencer) and
compiles a coast-to-coast validation summary alongside an upgraded 3-City
Interactive Leaflet/Esri GIS viewer (PA 1891 · TX 1911 · CA 1905).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from georeferencer import SanbornGeoreferencer
from scan_full_sheet import FullSheetScanner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("multicity_validation")

PROJECT_DIR = Path(__file__).parent.parent
CA_DIR = PROJECT_DIR / "data" / "samples" / "california_sanborn"
AL_QUEUE_PATH = PROJECT_DIR / "data" / "active_learning" / "california_sanborn" / "queue_manifest.json"
SF_AL_QUEUE_PATH = PROJECT_DIR / "data" / "active_learning" / "san_francisco_1905" / "queue_manifest.json"
OUTPUTS_DIR = PROJECT_DIR / "data" / "app_outputs"
REPORTS_DIR = PROJECT_DIR / "reports"
DOCS_DIR = PROJECT_DIR / "docs"
INTERACTIVE_MAP_PATH = REPORTS_DIR / "interactive_map.html"


def extract_existing_city_geojson(html_text: str, var_name: str) -> Dict[str, Any]:
    """Extract embedded GeoJSON object for an existing city from interactive_map.html."""
    pattern = rf"const\s+{var_name}\s*=\s*(\{{.*?\}});"
    match = re.search(pattern, html_text, flags=re.DOTALL)
    if not match:
        return {"type": "FeatureCollection", "features": []}
    return json.loads(match.group(1))


def scan_california_sanborn() -> Dict[str, Any]:
    """Run FullSheetScanner across native-DPI California LoC sheets and merge into one GeoJSON."""
    manifest_path = CA_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing California manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scanner = FullSheetScanner(confidence_threshold=0.40)

    combined_features: List[Dict[str, Any]] = []
    sheet_summaries: List[Dict[str, Any]] = []
    total_time = 0.0

    for sheet in manifest["sheets"]:
        img_path = CA_DIR / sheet["filename"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        georef = SanbornGeoreferencer.from_corners(
            image_width=w,
            image_height=h,
            west=float(sheet["west"]),
            north=float(sheet["north"]),
            east=float(sheet["east"]),
            south=float(sheet["south"]),
        )

        res = scanner.scan_sheet(
            image_path=img_path,
            georeferencer=georef,
            output_dir=OUTPUTS_DIR,
            sheet_id=sheet["sheet_id"],
            year=int(sheet["year"]),
        )
        total_time += float(res["scan_time_sec"])
        feats = res["geojson_data"].get("features", [])
        combined_features.extend(feats)

        tanks = sum(1 for f in feats if f["properties"]["class_name"] == "tanque_circular")
        labels = sum(1 for f in feats if f["properties"]["class_name"] == "rotulo_tanque")
        sheet_summaries.append(
            {
                "sheet_id": sheet["sheet_id"],
                "city": sheet["city"],
                "district": sheet["district"],
                "dimensions": f"{w}x{h}",
                "scan_time_sec": res["scan_time_sec"],
                "total_assets": len(feats),
                "tanks": tanks,
                "labels": labels,
            }
        )

    combined_geojson = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": combined_features,
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_geojson = OUTPUTS_DIR / "california-sanborn-combined_hazards.geojson"
    out_geojson.write_text(json.dumps(combined_geojson, indent=2), encoding="utf-8")

    return {
        "geojson": combined_geojson,
        "sheets": sheet_summaries,
        "total_scan_time_sec": round(total_time, 2),
        "total_assets": len(combined_features),
        "total_tanks": sum(1 for f in combined_features if f["properties"]["class_name"] == "tanque_circular"),
        "total_labels": sum(1 for f in combined_features if f["properties"]["class_name"] == "rotulo_tanque"),
    }


def build_three_city_interactive_map(
    data_williamsport: Dict[str, Any],
    data_beaumont: Dict[str, Any],
    data_sf: Dict[str, Any],
) -> None:
    """Generate upgraded 3-City Coast-to-Coast Interactive Leaflet GIS Viewer."""
    w_feats = data_williamsport.get("features", [])
    b_feats = data_beaumont.get("features", [])
    sf_feats = data_sf.get("features", [])

    w_tanks = sum(1 for f in w_feats if f["properties"]["class_name"] == "tanque_circular")
    w_labels = sum(1 for f in w_feats if f["properties"]["class_name"] == "rotulo_tanque")
    b_tanks = sum(1 for f in b_feats if f["properties"]["class_name"] == "tanque_circular")
    b_labels = sum(1 for f in b_feats if f["properties"]["class_name"] == "rotulo_tanque")
    sf_tanks = sum(1 for f in sf_feats if f["properties"]["class_name"] == "tanque_circular")
    sf_labels = sum(1 for f in sf_feats if f["properties"]["class_name"] == "rotulo_tanque")

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Hazard-Scan: Visor GIS Nacional Multi-Ciudad (PA · TX · CA)</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin=""/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
  <style>
    body, html {{ margin: 0; padding: 0; height: 100%; width: 100%; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }}
    #map {{ height: 100%; width: 100%; }}
    .dashboard-panel {{
      position: absolute;
      top: 15px;
      left: 15px;
      z-index: 1000;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      padding: 16px 20px;
      border-radius: 10px;
      box-shadow: 0 4px 20px rgba(0,0,0,0.20);
      max-width: 390px;
      border-left: 5px solid #d32f2f;
    }}
    .dashboard-panel h2 {{ margin: 0 0 6px 0; font-size: 17px; color: #1a202c; }}
    .dashboard-panel p {{ margin: 4px 0; font-size: 12.5px; color: #4a5568; line-height: 1.4; }}
    .city-switcher {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 6px;
      margin: 10px 0;
    }}
    .city-btn {{
      padding: 7px 6px;
      font-size: 11.5px;
      font-weight: 600;
      border: 1px solid #cbd5e0;
      background: #edf2f7;
      color: #2d3748;
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.2s ease;
    }}
    .city-btn.active {{
      background: #c62828;
      color: #ffffff;
      border-color: #b71c1c;
      box-shadow: 0 2px 6px rgba(198, 40, 40, 0.35);
    }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; text-transform: uppercase; margin-right: 4px; }}
    .badge-hrec {{ background: #ffebee; color: #c62828; border: 1px solid #ffcdd2; }}
    .badge-label {{ background: #e3f2fd; color: #1565c0; border: 1px solid #bbdefb; }}
    .stat-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0 6px 0; }}
    .stat-card {{ background: #f7fafc; padding: 8px; border-radius: 6px; border: 1px solid #edf2f7; text-align: center; }}
    .stat-num {{ font-size: 18px; font-weight: bold; color: #2d3748; }}
    .stat-label {{ font-size: 11px; color: #718096; }}
    .custom-popup .leaflet-popup-content-wrapper {{ border-radius: 8px; box-shadow: 0 3px 14px rgba(0,0,0,0.25); }}
    .popup-title {{ font-weight: bold; font-size: 14px; margin-bottom: 4px; }}
    .popup-desc {{ font-size: 12px; color: #4a5568; margin-bottom: 6px; }}
    .popup-meta {{ font-size: 11px; color: #718096; border-top: 1px solid #e2e8f0; padding-top: 4px; }}
  </style>
</head>
<body>

  <div id="map"></div>

  <div class="dashboard-panel">
    <h2>Hazard-Scan: Cobertura Nacional (3 Regiones)</h2>
    <p><strong>Auditoría Ambiental:</strong> ASTM E1527-21 (Phase I ESA · Costa a Costa)</p>

    <div class="city-switcher">
      <button id="btn-beaumont" class="city-btn active" onclick="switchCity('beaumont')">Beaumont, TX<br/>(1911)</button>
      <button id="btn-williamsport" class="city-btn" onclick="switchCity('williamsport')">Williamsport, PA<br/>(1891)</button>
      <button id="btn-ca" class="city-btn" onclick="switchCity('ca')">California LoC<br/>(1891–1917)</button>
    </div>

    <p id="city-info"><strong>Ubicación:</strong> Beaumont, Texas · Cuenca Spindletop</p>

    <div class="stat-grid">
      <div class="stat-card">
        <div class="stat-num" id="total-tanks" style="color: #c62828;">{b_tanks}</div>
        <div class="stat-label">Tanques (HREC)</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" id="total-labels" style="color: #1565c0;">{b_labels}</div>
        <div class="stat-label">Rótulos Históricos</div>
      </div>
    </div>

    <p style="margin-top: 8px; font-size: 11.5px;">
      <span class="badge badge-hrec">● Tanque Cilíndrico</span>
      <span class="badge badge-label">● Rótulo ASTM</span>
    </p>
    <p style="font-size: 11px; color: #718096; margin-top: 6px;">IA: YOLOv11 + HistoricalMapOCR (CLAHE/Tri-Rot) + EPSG:4326</p>
  </div>

  <script>
    const map = L.map('map', {{
      center: [30.086, -94.105],
      zoom: 15
    }});

    const osmLayer = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      maxZoom: 19,
      attribution: '© OpenStreetMap contributors | Hazard-Scan'
    }});

    const satelliteLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 19,
      attribution: 'Tiles &copy; Esri'
    }});

    satelliteLayer.addTo(map);

    const baseMaps = {{
      "Satélite (Esri World Imagery)": satelliteLayer,
      "Callejero (OpenStreetMap)": osmLayer
    }};

    const dataWilliamsport = {json.dumps(data_williamsport)};
    const dataBeaumont = {json.dumps(data_beaumont)};
    const dataSanFrancisco = {json.dumps(data_sf)};

    const cityConfig = {{
      beaumont: {{
        btnId: 'btn-beaumont',
        info: '<strong>Región Sur (Golfo):</strong> Beaumont, Texas (1911 · Cuenca Spindletop, Hoja 33)',
        tanks: '{b_tanks}',
        labels: '{b_labels}',
        data: dataBeaumont,
        fallbackCenter: [30.086, -94.105]
      }},
      williamsport: {{
        btnId: 'btn-williamsport',
        info: '<strong>Región Noreste:</strong> Williamsport, Pennsylvania (1891 · Distrito Industrial, Hoja 003)',
        tanks: '{w_tanks}',
        labels: '{w_labels}',
        data: dataWilliamsport,
        fallbackCenter: [41.239, -77.010]
      }},
      ca: {{
        btnId: 'btn-ca',
        info: '<strong>Región Oeste (Pacífico):</strong> California (Stockton 1917 · San Jose 1891 · Petaluma 1891 · LoC)',
        tanks: '{sf_tanks}',
        labels: '{sf_labels}',
        data: dataSanFrancisco,
        fallbackCenter: [37.954, -121.295]
      }}
    }};

    let currentLayerGroup = L.layerGroup().addTo(map);

    function createGeoJSONLayer(geojsonData) {{
      return L.geoJSON(geojsonData, {{
        style: function(feature) {{
          const isTank = feature.properties.class_name === 'tanque_circular';
          return {{
            color: isTank ? '#d32f2f' : '#1976d2',
            weight: 2.5,
            opacity: 0.9,
            fillColor: isTank ? '#ef5350' : '#42a5f5',
            fillOpacity: 0.4
          }};
        }},
        onEachFeature: function(feature, layer) {{
          const p = feature.properties;
          const isTank = p.class_name === 'tanque_circular';
          const badgeClass = isTank ? 'badge-hrec' : 'badge-label';
          const catLine = p.hazard_category && p.hazard_category !== 'unclassified'
            ? `<strong>Categoría ASTM:</strong> ${{p.hazard_category}}<br/>`
            : '';

          const popupContent = `
            <div class="custom-popup">
              <div class="popup-title" style="color: ${{isTank ? '#c62828' : '#1565c0'}};">
                ${{isTank ? '⚠️ ' + p.class_name : '🏷️ ' + p.class_name}}
              </div>
              <div style="margin: 4px 0;">
                <span class="badge ${{badgeClass}}">${{p.astm_e1527_status}}</span>
              </div>
              <div class="popup-desc">${{p.hazard_description}}</div>
              <div class="popup-meta">
                <strong>ID:</strong> ${{p.id}}<br/>
                ${{catLine}}
                <strong>Confianza IA:</strong> ${{(p.confidence * 100).toFixed(1)}}%<br/>
                <strong>Hoja Histórica:</strong> ${{p.parent_sheet}} (${{p.historical_year}})<br/>
                <strong>Coordenadas:</strong> Lat ${{p.centroid_lat.toFixed(6)}}, Lon ${{p.centroid_lon.toFixed(6)}}
              </div>
            </div>
          `;
          layer.bindPopup(popupContent);

          const marker = L.circleMarker([p.centroid_lat, p.centroid_lon], {{
            radius: isTank ? 7 : 5,
            fillColor: isTank ? '#c62828' : '#1565c0',
            color: '#ffffff',
            weight: 2,
            opacity: 1,
            fillOpacity: 0.9
          }}).bindPopup(popupContent);
          currentLayerGroup.addLayer(marker);
        }}
      }});
    }}

    function switchCity(cityKey) {{
      currentLayerGroup.clearLayers();
      Object.values(cityConfig).forEach(c => document.getElementById(c.btnId).classList.remove('active'));
      const cfg = cityConfig[cityKey];
      document.getElementById(cfg.btnId).classList.add('active');
      document.getElementById('city-info').innerHTML = cfg.info;
      document.getElementById('total-tanks').innerText = cfg.tanks;
      document.getElementById('total-labels').innerText = cfg.labels;

      const geoLayer = createGeoJSONLayer(cfg.data);
      currentLayerGroup.addLayer(geoLayer);
      if (cfg.data.features && cfg.data.features.length > 0) {{
        map.flyToBounds(geoLayer.getBounds().pad(0.25), {{ duration: 1.4 }});
      }} else {{
        map.flyTo(cfg.fallbackCenter, 14, {{ duration: 1.4 }});
      }}
    }}

    switchCity('ca');
    L.control.layers(baseMaps, null, {{ collapsed: false }}).addTo(map);
  </script>
</body>
</html>
"""
    INTERACTIVE_MAP_PATH.write_text(html, encoding="utf-8")
    logger.info("Updated 3-City Interactive GIS Map at %s", INTERACTIVE_MAP_PATH)


def main() -> None:
    existing_html = INTERACTIVE_MAP_PATH.read_text(encoding="utf-8")
    data_williamsport = extract_existing_city_geojson(existing_html, "dataWilliamsport")
    data_beaumont = extract_existing_city_geojson(existing_html, "dataBeaumont")

    ca_res = scan_california_sanborn()
    build_three_city_interactive_map(data_williamsport, data_beaumont, ca_res["geojson"])

    ca_al_summary = {}
    if AL_QUEUE_PATH.exists():
        ca_al_summary = json.loads(AL_QUEUE_PATH.read_text(encoding="utf-8"))

    sf_al_summary = {}
    if SF_AL_QUEUE_PATH.exists():
        sf_al_summary = json.loads(SF_AL_QUEUE_PATH.read_text(encoding="utf-8"))

    validation_summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "regions_validated": 3,
        "cities": [
            {
                "city": "Williamsport, PA",
                "region": "Northeast",
                "year": 1891,
                "role": "Training & In-Domain Test Corpus",
                "total_assets_mapped": len(data_williamsport.get("features", [])),
            },
            {
                "city": "Beaumont, TX",
                "region": "South / Gulf Coast",
                "year": 1911,
                "role": "Zero-Shot Out-of-State Validation #1 (Spindletop Oil Basin)",
                "total_assets_mapped": len(data_beaumont.get("features", [])),
            },
            {
                "city": "California (Stockton · San Jose · Petaluma)",
                "region": "West Coast / Pacific",
                "year": "1891–1917",
                "role": "Zero-Shot Out-of-State Validation #2 & Active Learning (Library of Congress)",
                "sheets_scanned": len(ca_res["sheets"]),
                "total_assets_mapped": ca_res["total_assets"],
                "total_tanks": ca_res["total_tanks"],
                "total_labels": ca_res["total_labels"],
                "scan_time_sec": ca_res["total_scan_time_sec"],
                "sheet_breakdown": ca_res["sheets"],
            },
        ],
        "active_learning_california_loc": {
            "total_tiles_scanned": ca_al_summary.get("total_tiles_scanned", 0),
            "candidate_tiles_with_signals": ca_al_summary.get("candidate_tiles_with_signals", 0),
            "selected_hard_examples": ca_al_summary.get("selected_hard_examples", 0),
            "annotation_budget_savings_pct": ca_al_summary.get("annotation_budget_savings_pct", 0.0),
            "total_yolo_detections": ca_al_summary.get("total_yolo_detections", 0),
            "total_symbolic_detections": ca_al_summary.get("total_symbolic_detections", 0),
        },
        "active_learning_sf_1905_lowres_domain_shift": {
            "total_tiles_scanned": sf_al_summary.get("total_tiles_scanned", 0),
            "candidate_tiles_with_signals": sf_al_summary.get("candidate_tiles_with_signals", 0),
            "selected_hard_examples": sf_al_summary.get("selected_hard_examples", 0),
            "annotation_budget_savings_pct": sf_al_summary.get("annotation_budget_savings_pct", 0.0),
            "total_yolo_detections": sf_al_summary.get("total_yolo_detections", 0),
            "total_symbolic_detections": sf_al_summary.get("total_symbolic_detections", 0),
        },
    }

    summary_path = REPORTS_DIR / "multicity_validation_summary.json"
    summary_path.write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")
    logger.info("Saved Multi-City Validation Summary to %s", summary_path)


if __name__ == "__main__":
    main()
