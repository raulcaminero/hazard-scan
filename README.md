# Hazard-Scan (Proyecto Sanborn)

**Pipeline Automatizado de Visión por Computadora y OCR para la Detección y Geolocalización de Pasivos Ambientales Históricos en Mapas Sanborn (1880–1922)**

[![Phase 0: Passed](https://img.shields.io/badge/Fase%200%20(Spike)-Passed%20(14%20Hits)-brightgreen)](docs/fase0_spike_report.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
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
    F0["Fase 0: Spike de Legibilidad\n(20 hojas · 1891)\nSUPERADA"] --> F1["Fase 1: Dataset & Anotación\n(Beaumont, TX · 300 crops)\nEN PROGRESO"]
    F1 --> F2["Fase 2: Tres Baselines\n(Hough, OCR léxico, YOLOv11/Detect_MGP)"]
    F2 --> F3["Fase 3: Evaluación Ciega & Preprint\n(Validación cruzada Williamsport · Paper)"]
```

* **Fase 0 (Spike de Legibilidad):** **SUPERADA.** Se validó empíricamente con 20 hojas de 1891 que rótulos históricos (`Oil`, `Storage`, `Boiler`, `Water`, `Gas`) son legibles por OCR en 2.94s/hoja. Ver [docs/fase0_spike_report.md](docs/fase0_spike_report.md).
* **Fase 1 (Dataset y Anotación):** **EN EJECUCIÓN.** Selección de Beaumont, Texas (1904–1911), redacción de la [Guía de Etiquetado](docs/guia_etiquetado.md) y generación del set de calibración de 300 recortes.
* **Fase 2 (Baselines):** Entrenamiento de 3 enfoques (Geométrico Hough, OCR Semántico, y Detector de Aprendizaje Profundo).
* **Fase 3 (Generalización):** Evaluación out-of-distribution en hojas no vistas de Williamsport, PA y publicación de métricas reproducibles.

---

## 3. Estructura del Proyecto

```
hazard-scan/
├── data/
│   ├── annotations/          # Configuraciones Label Studio y etiquetas Ground Truth
│   ├── samples/              # Hojas de mapas de muestra (excluidas de Git)
│   └── spike_results/        # Resultados cuantitativos del spike y crops de prueba
├── docs/
│   ├── fase0_spike_report.md # Informe de resultados de la Fase 0
│   └── guia_etiquetado.md    # Estándar y especificación formal de anotación
├── src/
│   ├── download_archive_sheets.py     # Ingesta de colecciones históricas
│   ├── fase0_full_evaluation.py       # Pipeline de evaluación de la Fase 0
│   ├── fase0_spike.py                 # Transformada de Hough + RapidOCR
│   └── prepare_annotation_dataset.py  # Generador de tiles para etiquetado
├── requirements.txt          # Dependencias (OpenCV, RapidOCR, NumPy, PyYAML)
└── README.md
```

---

## 4. Instalación y Uso Rápido

```bash
# 1. Clonar el repositorio
git clone https://github.com/raulcaminero/hazard-scan.git
cd hazard-scan

# 2. Configurar entorno virtual
python -m venv .venv
source .venv/Scripts/activate  # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar evaluación de legibilidad
python src/fase0_full_evaluation.py
```
