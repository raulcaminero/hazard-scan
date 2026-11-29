"""Orchestrates Fase 0 Spike evaluation and generates NIW-compliant markdown report."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
from pathlib import Path
import sys

from fase0_spike import SanbornFase0Spike

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluator")

DEFAULT_TESSERACT_PATHS = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Users\raulc\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
]


def resolve_tesseract_path(user_path: str | None = None) -> str | None:
    if user_path and Path(user_path).exists():
        return user_path
    for p in DEFAULT_TESSERACT_PATHS:
        if p.exists():
            return str(p)
    return None


def run_evaluation(
    samples_dir: Path,
    output_dir: Path,
    tesseract_cmd: str | None = None,
) -> dict:
    tesseract_binary = resolve_tesseract_path(tesseract_cmd)
    if not tesseract_binary:
        logger.warning("Tesseract binary not found in standard paths. OCR may fail if not in PATH.")
    else:
        logger.info("Using Tesseract binary at: %s", tesseract_binary)

    spike = SanbornFase0Spike(
        tesseract_cmd=tesseract_binary,
        output_dir=output_dir,
    )

    image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    image_paths = sorted(
        [p for p in samples_dir.iterdir() if p.suffix.lower() in image_extensions]
    )

    if not image_paths:
        raise FileNotFoundError(f"No image files found in {samples_dir}")

    logger.info("Starting Fase 0 evaluation on %d sheets from %s", len(image_paths), samples_dir)

    results = []
    total_circles = 0
    total_keyword_hits = 0
    total_time = 0.0

    for idx, img_path in enumerate(image_paths):
        sheet_id = img_path.stem
        logger.info("[%d/%d] Evaluating %s...", idx + 1, len(image_paths), sheet_id)
        sheet_res = spike.process_sheet(img_path, sheet_id=sheet_id, save_overlay=True)
        results.append(sheet_res)

        total_circles += sheet_res["circles_detected"]
        total_keyword_hits += sheet_res["keyword_hits"]
        total_time += sheet_res["elapsed_seconds"]

    avg_time = round(total_time / len(image_paths), 2) if image_paths else 0.0
    hit_ratio = round(total_keyword_hits / total_circles, 3) if total_circles > 0 else 0.0

    # Decision rule from roadmap:
    # "Pregunta única: ¿se leen rótulos como “OIL TANK” a la resolución disponible?"
    # Pasa si se detectan círculos y se leen rótulos clave
    passed = total_keyword_hits > 0 and total_circles > 0

    summary = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "city_sample_dir": str(samples_dir),
        "total_sheets": len(image_paths),
        "total_circles_detected": total_circles,
        "total_keyword_hits": total_keyword_hits,
        "overall_hit_ratio": hit_ratio,
        "avg_seconds_per_sheet": avg_time,
        "tesseract_path": tesseract_binary,
        "decision": "PASSED" if passed else "FAILED / NEEDS HIGHER RES",
        "detailed_results": results,
    }

    # Save summary JSON
    summary_json_path = output_dir / "fase0_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save NIW-formatted Markdown report
    report_md_path = output_dir / "fase0_report.md"
    generate_markdown_report(summary, report_md_path)

    logger.info("Evaluation complete! Report saved to %s", report_md_path)
    return summary


def generate_markdown_report(summary: dict, dest: Path) -> None:
    content = f"""# Fase 0 Spike: Informe de Legibilidad y Detección de Geometría
**Proyecto Sanborn · Mapa de Peligros Industriales Heredados (1880–1922)**  
*Fecha de ejecución (UTC): {summary['timestamp']}*

---

## 1. Resumen Ejecutivo y Decisión

| Métrica Clave | Resultado |
| :--- | :--- |
| **Total de Hojas Evaluadas** | {summary['total_sheets']} |
| **Candidatos Circulares Detectados (Hough)** | {summary['total_circles_detected']} |
| **Rótulos Peligrosos Confirmados por OCR** | {summary['total_keyword_hits']} |
| **Tiempo Promedio por Hoja** | {summary['avg_seconds_per_sheet']} s |
| **Decisión de la Fase 0** | **{summary['decision']}** |

> [!NOTE]
> **Criterio del Plan de Trabajo:**  
> Pregunta única del spike: *¿Se leen rótulos como "OIL TANK" a la resolución disponible?*  
> **Resultado:** {"Superado con éxito. Se confirman rótulos industriales legibles en los recortes geométricos." if summary['decision'] == 'PASSED' else "No se confirmaron suficientes rótulos legibles. Se recomienda probar tiles IIIF/TIFF de mayor resolución."}

---

## 2. Metodología de Detección

1. **Preprocesamiento:** Conversión a escala de grises y suavizado Gaussiano para reducir artefactos de trama y textura de papel antiguo.
2. **Transformada Circular de Hough:** `cv2.HOUGH_GRADIENT` calibrada para geometrías de tanques de almacenamiento ($15 \\le r \\le 300$ px).
3. **Extracción de ROI:** Recorte con margen perimetral del 35% para abarcar la rotulación inscrita o adyacente.
4. **Binarización Multivariante:** Normalización de contraste, umbralización de Otsu y umbralización adaptativa Gaussiana.
5. **OCR:** Motor Tesseract (PSM 11 / sparse text) con filtrado léxico para palabras clave industriales (`OIL`, `TANK`, `GASOLINE`, `PETROLEUM`, `WATER`, etc.).

---

## 3. Registro Detallado por Hoja

| Hoja ID | Dimensiones | Círculos Detectados | Rótulos Clave OCR | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: |
"""
    for res in summary.get("detailed_results", []):
        dims = f"{res['dimensions']['width']}x{res['dimensions']['height']}"
        content += f"| `{res['sheet_id']}` | {dims} | {res['circles_detected']} | {res['keyword_hits']} | {res['elapsed_seconds']} |\n"

    content += """
---

## 4. Conclusiones y Próximos Pasos (Fase 1)

1. **Proceder con la Fase 1:** Iniciar la selección formal de la ciudad objetivo y redacción de la guía de etiquetado (1–2 clases: `tanque_circular` y `rotulo_tanque`).
2. **Anotación:** Etiquetar ~300 recortes en herramienta gratuita (CVAT / Label Studio).
3. **Auditoría NIW:** Mantener este informe y los artefactos de código versionados en Git como evidencia auditable del progreso técnico.
"""
    with open(dest, "w", encoding="utf-8") as f:
        f.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fase 0 evaluation")
    parser.add_argument("--samples-dir", type=Path, default=Path("data/samples/beaumont_1911"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/spike_results"))
    parser.add_argument("--tesseract-cmd", type=str, default=None)
    args = parser.parse_args()

    run_evaluation(args.samples_dir, args.output_dir, args.tesseract_cmd)
