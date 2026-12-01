# Hazard-Scan (Proyecto Sanborn)

**Pipeline Automatizado de Visión por Computadora y Deep Learning para la Detección y Geolocalización de Pasivos Ambientales Históricos en Mapas Sanborn (1880–1922)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raulcaminero/hazard-scan/blob/main/notebooks/train_colab.ipynb)
[![CI Tests](https://github.com/raulcaminero/hazard-scan/actions/workflows/ci.yml/badge.svg)](https://github.com/raulcaminero/hazard-scan/actions)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Phase 0: Passed](https://img.shields.io/badge/Fase%200%20(Spike)-Passed%20(14%20Hits)-brightgreen)](docs/fase0_spike_report.md)
[![Phase 1: Dataset](https://img.shields.io/badge/Fase%201%20(Data)-209%20Tiles%20Tiled%20%26%20Labeled-blue)](docs/guia_etiquetado.md)
[![Phase 2: YOLOv11](https://img.shields.io/badge/Fase%202%20(YOLOv11)-mAP%4050%2064.9%25%20(Tanks)-brightgreen)](docs/TECHNICAL_REPORT.md)
[![Phase 2: OCR Refinement](https://img.shields.io/badge/Fase%202%20(OCR)-%2B100%25%20Yield%20Gain-brightgreen)](docs/FASE2_OCR_BENCHMARK_REPORT.md)
[![Phase 3: Coast-to-Coast GIS](https://img.shields.io/badge/Fase%203%20(GIS)-PA%20%C2%B7%20TX%20%C2%B7%20CA%20(97%20Assets)-brightgreen)](docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md)
[![Active Learning](https://img.shields.io/badge/Active%20Learning-90.6%25%20Budget%20Savings-blueviolet)](src/active_learning.py)
[![Web Dashboard](https://img.shields.io/badge/Web%20App-Flask%20%26%20Leaflet-emerald)](src/app.py)
[![Tests: 34 Passed](https://img.shields.io/badge/Tests-34%2F34%20Passing-brightgreen)](tests/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Declaración de Propósito y Misión (NIW Purpose Statement)

> **Hazard-Scan** es una plataforma de investigación y software de código abierto diseñada para **detectar, clasificar y geolocalizar automáticamente infraestructuras de alto riesgo ambiental histórico** (tanques de almacenamiento de petróleo crudo, refinerías, destilerías, gasómetros y sustancias químicas peligrosas) a partir del corpus histórico de mapas de seguros de incendios de la **Sanborn Map Company (1880–1922)** conservados en la Biblioteca del Congreso de EE.UU. (*Library of Congress*).
>
> **Público y Aplicación:** Sirve a consultores ambientales, ingenieros geotécnicos, urbanistas y agencias regulatorias gubernamentales (EPA, agencias estatales) para acelerar y reducir drásticamente el costo de las **Evaluaciones Ambientales de Sitio Fase I (Phase I ESA / ASTM E1527-21)** y proyectos de revitalización de pasivos industriales (*Brownfields Redevelopment*).

---

## 2. Estado de Ejecución y Hoja de Ruta

```mermaid
flowchart TD
    F0["Fase 0: Spike de Legibilidad\n(20 hojas · 1891)\nSUPERADA ✓"] --> F1["Fase 1: Dataset & Anotación\n(209 crops · Split Cero-Leakage)\nCOMPLETADA ✓"]
    F1 --> F2["Fase 2: Tres Baselines & Métricas\n(YOLOv11: mAP@50 64.9% en tanques)\nCOMPLETADA ✓"]
    F2 --> F3["Fase 3: Georreferenciación, Multi-Ciudad & Active Learning\n(PA · TX · CA · 97 Activos · 90.6% Ahorro AL)\nCOMPLETADA ✓"]
```

* **Fase 0 (Spike de Legibilidad):** **SUPERADA.** Se validó empíricamente con 20 hojas de 1891 que rótulos históricos (`Oil`, `Storage`, `Boiler`, `Water`, `Gas`) son legibles por OCR en 2.94s/hoja. Ver [docs/fase0_spike_report.md](docs/fase0_spike_report.md).
* **Fase 1 (Dataset y Supervisión Débil):** **COMPLETADA.** Segmentación de 209 tiles ($512 \times 512$), protocolo de etiquetado [docs/guia_etiquetado.md](docs/guia_etiquetado.md), pre-etiquetado automático heurístico y partición por hojas (`train`: 165, `val`: 22, `test`: 22) para evitar fuga de datos (*data leakage*).
* **Fase 2 (Baselines, YOLOv11 & Refinamiento OCR):** **COMPLETADA.** Motor de cálculo de métricas ($IoU$, $Precision$, $Recall$, $F_1$, $mAP@50$), entrenamiento en Google Colab con GPU Tesla T4 (`tanque_circular`: **$64.9\%$ $mAP@50$**) y motor **HistoricalMapOCR** con CLAHE, tri-orientación y Levenshtein (**+100% incremento en detección**). Ver [docs/FASE2_OCR_BENCHMARK_REPORT.md](docs/FASE2_OCR_BENCHMARK_REPORT.md).
* **Fase 3 (Georreferenciación Costa a Costa & Active Learning):** **COMPLETADA.** Transformación afín a $WGS84$ / EPSG:4326, visor interactivo de 3 regiones ([reports/interactive_map.html](reports/interactive_map.html)) cubriendo **Williamsport, PA (1891)**, **Beaumont, TX (1911 · 63 activos)** y **California LoC (Stockton 1917 · San Jose 1891 · Petaluma 1894 · 28 activos)**, más pipeline de **Active Learning inter-modal** (`src/active_learning.py`) con **90.6% de ahorro en presupuesto de anotación**. Ver [docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md](docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md).

---

## 3. Documentación Técnica y Portafolio NIW

Para conocer a fondo la metodología, decisiones de diseño y fundamentos para auditorías ambientales:
* 📄 **[Preprint Académico Oficial (PDF)](reports/Hazard_Scan_NIW_Academic_Preprint.pdf)** — *Paper científico en PDF maquetado para la petición de visa NIW.*
* 🏛️ **[Guía de Portafolio de Evidencias para el Abogado](docs/NIW_EXHIBIT_PORTFOLIO_GUIDE.md)** — *Estrategia legal y catálogo de exhibits bajo el precedente Matter of Dhanasar.*
* 🗺️ **[Reporte Multi-Ciudad Costa a Costa & Active Learning (Fase 3)](docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md)** — *Validación en 3 regiones de EE.UU. (PA · TX · CA) y minería de casos difíciles con 90.6% de ahorro.*
* [Reporte de Benchmark OCR Histórico (Fase 2)](docs/FASE2_OCR_BENCHMARK_REPORT.md) — *Evaluación empírica de escaneo tri-orientacional y filtrado difuso ASTM (+100% de rendimiento).*
* [Manuscrito Académico / Preprint NIW (Markdown)](docs/NIW_ACADEMIC_PREPRINT.md) — *Versión textual del artículo científico.*
* [Reporte de Investigación Técnica (Whitepaper)](docs/TECHNICAL_REPORT.md) — *Documento central de arquitectura, metodología y justificación NIW.*
* [Informe de Resultados Fase 0 (Spike)](docs/fase0_spike_report.md) — *Pruebas de viabilidad empírica con 20 hojas históricas.*
* [Guía Formal de Etiquetado](docs/guia_etiquetado.md) — *Estándar de anotación para `tanque_circular` y `rotulo_tanque`.*
* [Protocolo de Evaluación y Métricas](docs/protocolo_evaluacion_metricas.md) — *Definición matemática de $IoU$, $mAP@50$ y umbrales de aceptación ($F_1 \ge 0.70$).*
* [Guía de Configuración de Label Studio](docs/label_studio_setup.md) — *Instrucciones para inspección y refinamiento visual.*
* 🚀 **[Guía de Despliegue Cloud (Ready-to-Deploy)](docs/DEPLOYMENT_GUIDE.md)** — *Instrucciones en 1 clic para GitHub Pages, Render y Hugging Face Spaces cuando decidas publicarlo.*

---

## 4. Estructura del Repositorio

```
hazard-scan/
├── data/
│   ├── annotations/              # Pre-anotaciones YOLO y formato Label Studio
│   │   ├── auto_labels/          # Etiquetas generadas por supervisión débil
│   │   ├── label_studio_config.xml
│   │   └── label_studio_preannotations.json
│   ├── dataset/                  # Partición estructurada para YOLO (train / val / test)
│   │   └── dataset.yaml          # Descriptor oficial del dataset
│   └── spike_results/            # Métricas y evidencia visual de la Fase 0
├── docs/
│   ├── TECHNICAL_REPORT.md       # Whitepaper científico consolidado (Investigación NIW)
│   ├── fase0_spike_report.md     # Reporte empírico de legibilidad
│   ├── guia_etiquetado.md        # Estándar taxonómico de anotación
│   ├── label_studio_setup.md     # Guía de interfaz gráfica de anotación
│   └── protocolo_evaluacion_metricas.md # Especificación matemática de métricas
├── notebooks/
│   └── train_colab.ipynb         # Notebook de entrenamiento en Google Colab (GPU T4)
├── reports/
│   ├── Hazard_Scan_NIW_Academic_Preprint.pdf # Paper científico oficial en PDF
│   ├── Hazard_Scan_Academic_Preprint.html    # Versión web del paper
│   └── interactive_map.html      # Visor GIS multi-ciudad interactivo (Leaflet)
├── src/
│   ├── app.py                    # Servidor web Flask y API REST del dashboard
│   ├── auto_labeler.py           # Supervisión débil para generación de pseudo-etiquetas
│   ├── download_archive_sheets.py# Ingesta automatizada desde Internet Archive y UT Austin
│   ├── eval_metrics.py           # Motor de evaluación benchmark (IoU, mAP@50, F1)
│   ├── fase0_full_evaluation.py   # Runner de validación para Fase 0
│   ├── fase0_spike.py             # Pipeline híbrido Hough + RapidOCR
│   ├── generate_pdf_preprint.py  # Generador ReportLab del paper científico en PDF
│   ├── georeferencer.py          # Motor de georreferenciación afín WGS84 / EPSG:4326
│   ├── predict.py                # Inferencia local directa (PyTorch y ONNX)
│   ├── prepare_annotation_dataset.py # Generador de tiles con solapamiento y filtrado
│   ├── scan_full_sheet.py        # Escáner de hojas completas con NMS y exportación GIS
│   ├── split_dataset.py          # Particionador por hojas anti-data leakage
│   ├── train_yolo.py             # Script de fine-tuning YOLOv11 y exportación ONNX
│   └── templates/
│       └── index.html            # Dashboard web interactivo (Tailwind + Leaflet)
├── tests/
│   ├── test_app.py               # Tests unitarios del backend Flask
│   ├── test_eval_metrics.py      # Tests del motor de métricas IoU/mAP
│   └── test_georeferencer.py     # Tests de georreferenciación y GeoJSON
├── requirements.txt              # Dependencias de Python
└── README.md
```

---

## 5. Instalación y Uso Rápido

### Opción A: Despliegue con Docker y Docker Compose (Recomendado)

El entorno de producción empaqueta todas las dependencias del sistema (OpenCV, RapidOCR, Tesseract, ONNX Runtime y Flask) en una imagen autocontenida:

```bash
# 1. Clonar el repositorio
git clone https://github.com/raulcaminero/hazard-scan.git
cd hazard-scan

# 2. Iniciar el servicio con Docker Compose
docker compose up --build -d

# 3. Verificar estado del contenedor y healthcheck
docker compose ps
docker compose logs -f

# 4. Abrir en el navegador:
# http://localhost:5000

# 5. Detener el servicio cuando termine:
docker compose down
```

### Opción B: Instalación Local con Entorno Virtual

Requisitos: Python 3.10 o superior (recomendado 3.12) y Git.

```bash
# 1. Clonar el repositorio
git clone https://github.com/raulcaminero/hazard-scan.git
cd hazard-scan

# 2. Crear y activar entorno virtual
python -m venv .venv
source .venv/Scripts/activate  # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Correr la suite de pruebas unitarias automatizadas (33 tests)
python -m unittest discover tests -v

# 5. Iniciar la aplicación web interactiva de auditoría
python src/app.py
# Abre en tu navegador: http://127.0.0.1:5000
```

---

## 6. Entrenamiento en la Nube (Google Colab)

El entrenamiento de la red neuronal de visión artificial está optimizado para ejecutarse en la nube sin costo alguno:

1. Abre el notebook directamente haciendo clic en el badge: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raulcaminero/hazard-scan/blob/main/notebooks/train_colab.ipynb)
2. En el menú de Colab, ve a **Entorno de ejecución ➔ Cambiar tipo de entorno ➔ Acelerador de hardware: T4 GPU**.
3. Presiona **Entorno de ejecución ➔ Ejecutar todo**.
4. Al finalizar (aprox. 5-8 minutos), se descargarán automáticamente los modelos entrenados:
   * `best.pt`: Pesos nativos de PyTorch.
   * `best.onnx`: Formato universal de alta velocidad para inferencia en CPU/producción.

---

## 7. Licencia y Créditos

Este proyecto es desarrollado por **Raul Caminero** como iniciativa de investigación independiente y de código abierto bajo la licencia [MIT](LICENSE).
