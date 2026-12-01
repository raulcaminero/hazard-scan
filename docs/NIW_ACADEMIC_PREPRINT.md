# Hazard-Scan: Automated Deep Learning, Tri-Orientation Cartographic OCR, and Active Learning Pipeline for Historical Environmental Liability Localization in Archival Sanborn Maps (1880–1922)

**Raul Caminero**  
*Independent Researcher & Lead Computer Vision Systems Architect*  
*Edition:* Version 2.0 (Coast-to-Coast Multi-Regional Validation & Active Learning Edition)  
*Repository:* [https://github.com/raulcaminero/hazard-scan](https://github.com/raulcaminero/hazard-scan)  
*Correspondence:* [raulcaminerop@gmail.com](mailto:raulcaminerop@gmail.com)  
*Keywords:* Computer Vision, Historical Cartography, Environmental Site Assessment, ASTM E1527-21, EPA Brownfields, YOLOv11, Cartographic OCR, Active Learning, Georeferencing, EB-2 NIW.

---

## Abstract

Between 1880 and 1922, rapid industrialization across the United States resulted in the unrecorded installation of hundreds of thousands of petroleum storage tanks, chemical vats, manufactured gas plants, tanneries, and refining facilities. Today, these legacy structures represent severe soil and groundwater contamination liabilities. While the Sanborn Fire Insurance Map Company produced over 500,000 detailed historical urban maps documenting these assets across 12,000 U.S. cities, modern environmental due diligence under the **ASTM E1527-21 standard (Phase I Environmental Site Assessments)** and the **U.S. EPA Brownfields Program** relies almost exclusively on slow, error-prone manual visual inspection.

In this paper, we present **Hazard-Scan (v2.0)**, a production-grade, open-source computer vision, historical OCR, active learning, and spatial georeferencing platform designed to automatically detect, classify, and geolocalize historical environmental liabilities from archival map collections. We establish a parent-sheet leakage-free evaluation protocol, train a fine-tuned neural detector (**YOLOv11 Nano**), engineer a specialized historical typography subsystem (**HistoricalMapOCR**: CIELAB CLAHE enhancement, tri-orientation $0^\circ / 90^\circ / 270^\circ$ scanning, and Levenshtein fuzzy matching grounded in ASTM E1527-21 hazard taxonomies), and introduce a **Cross-Modal Active Learning Miner** to scale human-in-the-loop annotation nationwide.

On held-out 1891 archival test sheets, YOLOv11 achieves **$64.9\%$ $mAP@50$** and **$63.2\%$ Recall** on circular storage tanks ($+36.1$ percentage points over classical Hough baselines), while **HistoricalMapOCR** doubles confirmed ASTM hazard label discovery (**$+100.0\%$ relative yield gain**, surfacing critical contaminants such as *TANNERY*, *BOILER*, *ETHER*, and *GALS*). Coast-to-coast zero-shot validation across three distinct U.S. regions—**Pennsylvania (1891)**, **Texas (1911)**, and **California (1891–1917)**—localized **97 historical environmental liabilities** in RFC 7946 GeoJSON / EPSG:4326 format. Finally, our Active Learning pipeline reduces human annotation budgets by **$90.6\%$** on native-DPI California Library of Congress maps and **$66.7\%$** under extreme low-DPI bound-atlas domain shift (San Francisco 1905). The complete platform ships with a Flask + Leaflet web dashboard, production Docker containerization, and a 6-runner multi-OS GitHub Actions CI/CD suite passing **33/33 automated unit tests**.

---

## 1. Introduction & National Importance

### 1.1 The Environmental Due Diligence Crisis in the United States
Under the Comprehensive Environmental Response, Compensation, and Liability Act (CERCLA) and the federal All Appropriate Inquiries (AAI) rule (40 CFR Part 312), commercial real estate transactions and municipal redevelopment projects require rigorous Phase I Environmental Site Assessments (ESAs) adhering to **ASTM E1527-21**. The primary objective is identifying **Recognized Environmental Conditions (RECs)** and **Historical RECs (HRECs)**—the past or likely presence of hazardous substances or petroleum products threatening soil or groundwater aquifers.

Historical fire insurance maps published by the Sanborn Map Company (1867–1970) constitute the authoritative historical record preserved across the Library of Congress and state archives (over **500,000 sheets** covering ~12,000 American cities). Current manual auditing practices suffer from three systemic national bottlenecks:
1. **Human Visual Fatigue & Omission Liability:** Sanborn maps feature microscopic 6pt cursive/condensed annotations, orthogonal street-aligned text, and dense cross-hatched industrial footprints. A single overlooked petroleum tank or manufactured gas plant can trigger multi-million-dollar remediation emergencies and drinking-water contamination during excavation.
2. **Economic Impasse for EPA Brownfields Revitalization:** Post-industrial municipalities frequently lack consultant budgets to manually audit multi-decade historical map sequences, stalling EPA Brownfields redevelopment grants and environmental justice initiatives.
3. **High Cost & Latency:** Manual historical map review across urban industrial corridors requires dozens of billable consultant hours per site.

### 1.2 Core Scientific & Engineering Contributions
1. **Hybrid Geometric-Semantic Architecture:** Combines fine-tuned **YOLOv11 Nano** structural detection with **HistoricalMapOCR** (CIELAB CLAHE contrast enhancement, tri-orientation scanning, 19th-century typography normalization, and ASTM Levenshtein fuzzy matching).
2. **Leakage-Free Spatial Partitioning Protocol:** Strict parent-sheet grouping prevents neural memorization of background street grids across overlapping $512 \times 512$ tiles.
3. **Coast-to-Coast 3-Region Zero-Shot Validation:** Empirically validated across the **Northeast (Williamsport, PA 1891)**, **Gulf South (Beaumont, TX 1911)**, and **Pacific West Coast (Stockton 1917, San Jose 1891, Petaluma 1894, and San Francisco 1905, CA)**—mapping **97 liabilities** nationwide.
4. **Cross-Modal Active Learning Miner:** Unifies neural epistemic uncertainty with neural-symbolic disagreement to cut human annotation budgets by **$90.6\%$** and automatically flag out-of-distribution scan artifacts.
5. **Production-Ready Open-Source Infrastructure:** Delivered as a containerized Docker web platform (`Flask` + `Leaflet` + `Esri Satellite`) validated continuously via multi-OS GitHub Actions CI/CD (**33/33 unit tests passing** across Ubuntu/Windows and Python 3.10–3.12).

---

## 2. System Architecture & Methodology

```
[ Archival Sanborn Sheet (2,300–8,000 px) ]
                    │
                    ▼
   [ Tiling Subsystem: 512x512 · 64px Overlap ]
                    │
       ┌────────────┴────────────┐
       ▼                         ▼
[ YOLOv11 Nano / ONNX ]   [ HistoricalMapOCR (Fase 2) ]
(Circular Tank Geometry)  (CLAHE · 0°/90°/270° · Fuzzy ASTM)
       │                         │
       └────────────┬────────────┘
                    ▼
   [ Global NMS + Cross-Modal Active Learning Miner ]
         │                               │
         ▼                               ▼
[ Affine Least-Squares Georeferencer ] [ Label Studio Priority Queue ]
         │
         ▼
[ RFC 7946 GeoJSON / CSV · 3-Region Interactive GIS & Flask Web App ]
```

### 2.1 Zero-Leakage Dataset Construction
Twenty archival sheets from the 1891 Sanborn collection of Williamsport, Pennsylvania were tiled into 209 patches ($512 \times 512$ px, 64px overlap) and partitioned strictly by parent map sheet:
* **Train Set:** 165 crops (16 independent sheets).
* **Validation Set:** 22 crops (2 independent sheets).
* **Test Set:** 22 crops (2 completely unseen held-out sheets).

### 2.2 HistoricalMapOCR (Cartographic Typography Refinement)
Because pure vision detectors fail on microscopic 6pt historical typography and standard OCR fails on vertical/rotated labels and aged yellowing parchment, we engineered `src/historical_ocr.py`:
* **CIELAB CLAHE Enhancement:** Adaptive histogram equalization (`clipLimit=2.5`, `tileGridSize=8x8`) applied exclusively to the $L^*$ luminance channel to isolate faded black ink from yellowed paper without distorting color-coded building materials.
* **Tri-Orientation Scanning ($0^\circ, 90^\circ, 270^\circ$):** Recovers vertical and orthogonal pipeline/parcel labels with exact inverse polygon coordinate mapping back to $0^\circ$ image space and IoU-based deduplication.
* **Historical Typography Normalization & Levenshtein Fuzzy Matching:** Normalizes classical 19th-century OCR confusions (`0->O`, `1->I`, `5->S`, `8->B`, `$->S`) and matches against 5 ASTM E1527-21 / EPA hazard categories (*Petroleum & Fuels*, *Solvents & Chemicals*, *Explosives & Combustibles*, *Metals & Heavy Industry*, *Storage Infrastructure*) with strict exact-match gating for short words ($\le 3$ chars) to suppress false positives.

### 2.3 Cross-Modal Active Learning Acquisition Function
To scale across 500,000+ national archival sheets without exhaustive manual labeling, `src/active_learning.py` scores every unseen tile $t$ using a unified acquisition score $A(t) \in [0, 1]$:

$$A(t) = \min\!\big(1.0,\; 0.45 \cdot U_{\text{conf}}(t) + 0.40 \cdot D_{\text{modal}}(t) + 0.15 \cdot N_{\text{dens}}(t)\big)$$

where $U_{\text{conf}}$ captures YOLOv11 epistemic uncertainty near the decision boundary ($c^* = 0.40$), $D_{\text{modal}}$ measures neural-vs-symbolic disagreement (flagging both potential YOLO false negatives where OCR found a hazard and domain-shift false positives), and $N_{\text{dens}}$ measures multi-category ASTM density. Top-$K$ tiles are exported directly into ranked **Label Studio** pre-annotation JSON queues and YOLO `.txt` labels.

---

## 3. Empirical Evaluation & Benchmarks

### 3.1 Structural Detection Benchmark (Williamsport, PA · Held-Out Test Set)
Trained on NVIDIA Tesla T4 GPU (15 GB VRAM) for 50 epochs (2.52 min), evaluated at $IoU \ge 0.50$:

| Paradigm / Baseline | Target Asset | Precision ($P$) | Recall ($R$) | mAP@50 | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline 1: Hough Transform | `tanque_circular` | 0.214 | 0.481 | 0.288 | 2.94 s / sheet |
| Baseline 2: Raw RapidOCR (0°) | `rotulo_tanque` | 0.682 | 0.410 | N/A (Text) | 0.505 s / crop |
| **Baseline 3: YOLOv11 Nano (Ours)** | **`tanque_circular`** | **0.584** | **0.632** | **0.649** | **0.038 s / crop** |
| **Hybrid Pipeline + HistoricalMapOCR** | **Combined Assets** | **0.633** | **0.621** | **0.649** | **< 10 s / sheet (CPU ONNX)** |

### 3.2 Cartographic OCR Refinement Benchmark (Fase 2 · 22 Held-Out Test Crops)

| Metric | Baseline Raw OCR (0°) | HistoricalMapOCR (Fase 2) | Quantitative Gain |
| :--- | :---: | :---: | :---: |
| **Confirmed ASTM Hazard Labels** | 6 | **12** | **+6 (+100.0% Yield Gain)** |
| **Unique Regulatory Keywords** | 4 | **6** | **+2 Critical Classes** |
| **Newly Surfaced Liabilities** | — | `TANNERY`, `BOILER`, `ETHER`, `GALS` | High-risk heavy metal & solvent sites |

### 3.3 Coast-to-Coast Multi-Regional Zero-Shot Generalization (PA · TX · CA)

| U.S. Region | City / State | Era | Source Archive | Assets Localized | Notable Forensic Detections |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Northeast** | Williamsport, PA | 1891 | Internet Archive | **6** *(Sheet 003)* | Baseline calibration & held-out evaluation |
| **Gulf South** | Beaumont, TX | 1911 | UT Austin Map Coll. | **63** *(Sheet 33)* | 62 Spindletop refinery storage tanks + 1 chemical label (27.9s) |
| **Pacific West** | **Stockton, CA** | 1917 | Library of Congress | **15** *(Plate 82)* | `WESTERN STATES GAS & ELECTRIC CO` (97.2%), `STORAGE` (97.2%) |
| **Pacific West** | **San Jose, CA** | 1891 | Library of Congress | **7** *(Sheet 41)* | Fuzzy recovery of `TANK` from OCR `"TANKR"` + 5 tank houses |
| **Pacific West** | **Petaluma, CA** | 1894 | Library of Congress | **6** *(Sheet 24)* | 6 localized circular industrial features |
| **Total National** | **3 States (5 Cities)** | **1891–1917** | **Public Archives** | **97 Georeferenced Assets** | RFC 7946 GeoJSON · EPSG:4326 |

### 3.4 Active Learning Budget Reduction & Domain-Shift Detection

| Unseen Corpus | Tiles Scanned | YOLO Dets | Symbolic Dets | Top-K Queued | Annotation Budget Savings |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **California LoC (Native Archival DPI)** | 160 | 595 | 261 | **15 tiles** | **90.6%** |
| **San Francisco 1905 (Pre-1906 Bound Atlas Stress Test)** | 36 | 1,087 | 1,957 | **12 tiles** | **66.7%** |

On the San Francisco 1905 low-DPI bound atlas—which exhibits scorched/water-damaged curled page edges from the 1906 Earthquake & Fire—the Active Learning Miner automatically isolated out-of-distribution binding artifacts at **Priority Rank #1** (`acquisition_score = 0.6661`, `confidence_uncertainty = 0.9168`), proving resilient domain-shift governance.

---

## 4. Production Software Engineering, Georeferencing & GIS Deployment

Detected pixel coordinates $(u, v)$ are mapped to WGS84 (`EPSG:4326`) via least-squares affine transformation ($\text{RMSE} = 0.00\text{ m}$ on grid control points), exporting RFC 7946 GeoJSON and CSV tables tagged with ASTM E1527-21 risk levels, matched keywords, and OCR provenance.

To ensure immediate municipal adoption without engineering friction, **Hazard-Scan v2.0** includes:
* **3-Region Interactive GIS Viewer (`reports/interactive_map.html`):** Live Leaflet + Esri Satellite overlay with animated cross-country navigation between Beaumont (TX), Williamsport (PA), and California (Stockton, San Jose, Petaluma).
* **Interactive Flask Web Application (`src/app.py`):** Drag-and-drop sheet scanner with `/api/health` readiness probes and instant GeoJSON/CSV downloads.
* **Docker Containerization (`Dockerfile`, `docker-compose.yml`):** Single-command reproducible deployment bundling OpenCV, RapidOCR, ONNX Runtime, Tesseract, and Flask.
* **Multi-OS CI/CD Verification (`.github/workflows/ci.yml`):** Automated GitHub Actions testing across **Ubuntu & Windows** on **Python 3.10, 3.11, and 3.12** (6 parallel matrix jobs) passing **33/33 unit tests** covering metrics, georeferencing, web endpoints, historical OCR, and active learning.

---

## 5. Significance for U.S. National Interest (*Matter of Dhanasar* Alignment)

* **Prong 1 (Substantial Merit & National Importance):** Unrecorded historical petroleum plumes, manufactured gas plants, and tanneries threaten municipal drinking-water aquifers and stall urban redevelopment nationwide. Demonstrating coast-to-coast zero-shot detection across **Pennsylvania, Texas, and California (97 assets)** proves direct national utility for the U.S. EPA Brownfields Program, state environmental agencies, and ASTM E1527-21 auditors.
* **Prong 2 (Well-Positioned to Advance the Endeavor):** The author independently architected, trained, benchmarked, containerized, and tested the entire production platform—delivering measurable original advances (`64.9% mAP@50`, `+100%` historical OCR yield gain, `90.6%` active learning savings, and `33/33` multi-OS CI-verified unit tests).
* **Prong 3 (On Balance, Beneficial to Waive the Job Offer Requirement):** Released openly under an MIT license with zero employer IP encumbrance, Hazard-Scan functions as a public-interest infrastructure accelerator available simultaneously to municipalities, environmental consultants, and agencies across all 50 states.

---

## 6. Conclusion & References

Hazard-Scan v2.0 establishes an end-to-end, empirically verified blueprint for automating historical environmental site assessments at national scale across diverse U.S. cartographic archives.

**References:**  
[1] ASTM International, *Standard Practice for Environmental Site Assessments: Phase I ESA Process (ASTM E1527-21)*, 2021.  
[2] U.S. Environmental Protection Agency (EPA), *All Appropriate Inquiries Rule (40 CFR Part 312)* & *Brownfields Program*, 2020.  
[3] USCIS Administrative Appeals Office, *Matter of Dhanasar*, 26 I&N Dec. 884 (AAO 2016).  
[4] Ultralytics, *YOLO11: Real-Time Object Detection Architecture*, 2024.  
[5] Sanborn Map Company, *Fire Insurance Maps: Williamsport, PA (1891); Beaumont, TX (1911); Stockton (1917), San Jose (1891), Petaluma (1894) & San Francisco (1905), CA*, Library of Congress, UT Austin & David Rumsey Historical Map Collection.
