# Reporte de Evaluación Fase 3: Expansión Multi-Ciudad Costa a Costa y Pipeline de Active Learning

**Proyecto:** Hazard-Scan · Automated Historical Environmental Liability Detection  
**Estándar Regulatorio:** ASTM E1527-21 (Phase I Environmental Site Assessments) & EPA Brownfields  
**Fecha de Evaluación:** 2026-11-30  
**Cobertura Geográfica Validada:** 3 Regiones de Estados Unidos (Noreste · Golfo Sur · Costa Oeste/Pacífico)

---

## 1. Resumen Ejecutivo: Generalización Nacional Costa a Costa

Para demostrar que **Hazard-Scan** no está sobreajustado a un único estilo cartográfico regional y posee **alcance de importancia nacional (*National Importance*)** para auditorías ambientales en todo Estados Unidos, en la Fase 3 se incorporó un tercer estado y región geográfica (**California — Costa Oeste/Pacífico**) utilizando mapas históricos de dominio público de la **Biblioteca del Congreso de EE.UU. (Library of Congress)** y el **David Rumsey Historical Map Collection**.

| Región de EE.UU. | Ciudad / Estado | Año | Rol en Evaluación | Activos Localizados | Destacados ASTM E1527-21 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Noreste** | Williamsport, **PA** | 1891 | Entrenamiento y Test Ciego In-Domain | **6** *(Hoja 003)* | 64.9% mAP@50 en tanques; detección OCR de `TANNERY`, `STORAGE`, `BOILER` |
| **Sur (Golfo)** | Beaumont, **TX** | 1911 | Validación Zero-Shot #1 (Cuenca Spindletop) | **63** *(Hoja 33)* | 62 tanques petroleros + 1 rótulo químico en 27.9 s |
| **Oeste (Pacífico)** | **California** *(Stockton · San Jose · Petaluma)* | 1891–1917 | Validación Zero-Shot #2 + Active Learning | **28** *(3 hojas LoC)* | `WESTERN STATES GAS & ELECTRIC CO` (97.2%), `STORAGE` (97.2%), `TANK` recuperado por fuzzy matching desde `"TANKR"` |
| **Total Nacional** | **3 Estados (PA · TX · CA)** | **1891–1917** | **Visor GIS Interactivo EPSG:4326** | **97 activos** | Exportación RFC 7946 GeoJSON + CSV + Dashboard Web |

---

## 2. Desglose Empírico en California (Library of Congress)

Las tres hojas archivísticas de alta resolución fueron escaneadas en CPU sin reentrenamiento (*zero-shot*) combinando el detector geométrico, **HistoricalMapOCR (Fase 2: CLAHE + Tri-Orientación + Levenshtein)** y el georreferenciador afín:

| Hoja Histórica | Ciudad / Distrito | Resolución | Tiempo de Escaneo | Tanques | Rótulos ASTM | Total Activos |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ca-stockton-1917-082` | Stockton, CA · Mormon Channel / Western States Gas & Electric Co. | 2928 × 3400 px | 45.07 s | 12 | 3 | **15** |
| `ca-sanjose-1891-004` | San Jose, CA · Taylor St. & N. First St. Tank Houses | 2337 × 3400 px | 31.44 s | 5 | 2 | **7** |
| `ca-petaluma-1894-024` | Petaluma, CA · 2nd–6th St. Corridor (Dic. 1894) | 2866 × 3400 px | 34.92 s | 6 | 0 | **6** |
| **Total California** | **3 Municipios de California** | **Native LoC DPI** | **111.43 s** | **23** | **5** | **28** |

**Hallazgos forenses verificados en California:**
* **Stockton (1917, Plate 82):** Localización georreferenciada con 97.2% de confianza de **`WESTERN STATES GAS & ELECTRIC CO`** (planta histórica de gas manufacturado y transformadores eléctricos en `37.948446, -121.291828`) y **`STORAGE`** junto a las vías del ferrocarril *Atchison, Topeka & Santa Fé* (`37.944822, -121.290676`).
* **San Jose (1891, Sheet 41):** Validación directa de la sinergia Fase 2 + Fase 3: el OCR bruto transcribió el rótulo de una casa de tanque como `"TANKR"`, y el emparejamiento difuso Levenshtein de `HistoricalMapOCR` lo corrigió automáticamente al término regulatorio canónico **`TANK`** (`storage_infrastructure`).

---

## 3. Pipeline de Active Learning y Minería de Casos Difíciles (`src/active_learning.py`)

Para escalar **Hazard-Scan** a miles de hojas históricas nacionales sin incurrir en costos prohibitivos de anotación manual, se diseñó un motor de **Active Learning Multi-Modal** que combina la red neuronal entrenada (**YOLOv11 `best.pt`**) con el subsistema simbólico (**Hough + `HistoricalMapOCR`**).

### Función de Adquisición $A(t)$

Para cada recorte $t$ de $512 \times 512$ px, el sistema calcula una puntuación de prioridad $A(t) \in [0, 1]$:

$$A(t) = \min\!\big(1.0,\; 0.45 \cdot U_{\text{conf}}(t) + 0.40 \cdot D_{\text{modal}}(t) + 0.15 \cdot N_{\text{dens}}(t)\big)$$

donde:
1. **$U_{\text{conf}}(t)$ (Incertidumbre Epistémica):** Mide la proximidad de las predicciones de YOLOv11 a la frontera de decisión ($c^* = 0.40$, banda $[0.15, 0.65]$).
2. **$D_{\text{modal}}(t)$ (Desacuerdo Inter-Modal):** Penaliza divergencias entre la modalidad neuronal (YOLO) y la simbólica (OCR/geometría), aislando tanto posibles falsos negativos de YOLO (donde el OCR sí encontró un pasivo) como falsos positivos por *domain shift*.
3. **$N_{\text{dens}}(t)$ (Densidad y Diversidad ASTM):** Premia recortes con múltiples categorías regulatorias simultáneas.

### Resultados Cuantitativos de Ahorro en Anotación

| Corpus Minado | Tiles Escaneados | Detecciones YOLO | Detecciones Simbólicas | Cola Priorizada (Top-K) | Ahorro de Presupuesto de Anotación |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **California LoC (Alta Resolución)** | 160 | 595 | 261 | **15 tiles** | **90.6%** |
| **San Francisco 1905 (Atlas Encuadernado Pre-1906 · Prueba de Estrés *Domain Shift*)** | 36 | 1,087 | 1,957 | **12 tiles** | **66.7%** |

> **Hallazgo Científico sobre *Domain Shift* en San Francisco 1905:** Al someter el modelo entrenado en hojas planas de alta resolución (Williamsport 1891) a escaneos de atlas encuadernados de doble página con daños por agua/fuego de 1906 y menor DPI (`1536 px`), YOLO disparó falsos positivos sobre bordes de páginas curvados y rosas de los vientos. El motor de Active Learning detectó automáticamente esa divergencia y colocó exactamente esos bordes conflictivos en el **Rango #1** de la cola de revisión (`acquisition_score = 0.6661`, `confidence_uncertainty = 0.9168`), exportando archivos listos para importar en **Label Studio** (`label_studio_active_queue.json`) y pre-etiquetas YOLO (`.txt`).

---

## 4. Artefactos Generados y Evidencia para Petición EB-2 NIW

* **Visor GIS Interactivo Costa a Costa (3 Regiones):** [reports/interactive_map.html](file:///C:/Users/raulc/Documents/Repositories/sanborn/reports/interactive_map.html) — con vuelos animados entre **Beaumont (TX)**, **Williamsport (PA)** y **California (Stockton · San Jose · Petaluma)**.
* **Resumen Estructurado JSON:** [reports/multicity_validation_summary.json](file:///C:/Users/raulc/Documents/Repositories/sanborn/reports/multicity_validation_summary.json).
* **Colas de Active Learning para Label Studio:** `data/active_learning/california_sanborn/label_studio_active_queue.json` y `data/active_learning/san_francisco_1905/label_studio_active_queue.json`.
* **Dashboard Web Actualizado:** [src/app.py](file:///C:/Users/raulc/Documents/Repositories/sanborn/src/app.py) soporta ahora escaneo interactivo directo de 5 hojas históricas en 3 estados (PA, TX y CA).
* **Pruebas Unitarias:** 8 nuevas pruebas en [tests/test_active_learning.py](file:///C:/Users/raulc/Documents/Repositories/sanborn/tests/test_active_learning.py), elevando la suite automatizada a **33/33 pruebas pasando**.
