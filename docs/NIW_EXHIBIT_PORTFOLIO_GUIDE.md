# EB-2 NIW Evidentiary Portfolio & Attorney Exhibit Index Guide (Edition 2.0)

**PROJECT:** Hazard-Scan v2.0 (Automated Environmental Liability Localization, Cartographic OCR & Active Learning Platform)  
**PETITIONER:** Raul Caminero  
**CLASSIFICATION:** Employment-Based Second Preference National Interest Waiver (EB-2 NIW)  
**LEGAL STANDARD:** *Matter of Dhanasar*, 26 I&N Dec. 884 (AAO 2016)  
**PURPOSE:** Comprehensive evidentiary dossier and attorney brief-drafting memorandum for Form I-140 filing or Response to Request for Evidence (RFE).

---

## 1. Executive Summary of Proposed Endeavor

The Petitioner’s proposed endeavor centers on the research, engineering, open-source publication, and national deployment of **Hazard-Scan v2.0**, a containerized computer vision, historical cartographic OCR, cross-modal active learning, and geospatial intelligence (GIS) platform. The platform automates the detection, ASTM regulatory classification, and WGS84 georeferencing of historical high-hazard industrial infrastructure (unrecorded subterranean petroleum storage tanks, manufactured gas plants, tanneries, boilers, chemical vats, and refineries operating between 1880 and 1922) across archival Sanborn Fire Insurance Maps preserved by the Library of Congress and regional U.S. archives.

By combining fine-tuned deep neural detection (**YOLOv11 Nano**), an original historical typography engine (**HistoricalMapOCR**: CIELAB CLAHE + tri-orientation scanning + Levenshtein fuzzy matching), **Cross-Modal Active Learning**, and sub-meter affine georeferencing, the endeavor directly resolves systemic national bottlenecks in:
1. **ASTM E1527-21 Environmental Site Assessments (Phase I ESAs)** mandated under CERCLA and 40 CFR Part 312 (*All Appropriate Inquiries*).
2. The **U.S. Environmental Protection Agency (EPA) Brownfields Revitalization Program**, empowering economically distressed municipalities across all 50 states to accelerate contaminated land reclamation and protect public drinking-water aquifers.

---

## 2. Master Exhibit Index (Exhibits A–I)

The following catalog organizes all verifiable, self-contained documentary and technical exhibits ready for submission to USCIS:

| Exhibit ID | Exhibit Title | Repository Asset Path | Legal & Evidentiary Value (*Dhanasar*) |
| :---: | :--- | :--- | :--- |
| **Exhibit A** | **Official Academic Preprint PDF (Edition 2.0)** | `reports/Hazard_Scan_NIW_Academic_Preprint.pdf` | Publication-grade 2-page IEEE/Nature-styled vector PDF establishing original authorship, mathematical rigor (`64.9% mAP@50`, `+100%` OCR gain, `97` mapped liabilities, `90.6%` active learning savings), and *Dhanasar* nexus. |
| **Exhibit B** | **Technical Research Whitepaper & Architecture Decision Records (ADRs)** | `docs/TECHNICAL_REPORT.md` | Proves senior systems architecture mastery, leakage-free spatial data partitioning, and regulatory engineering alignment. |
| **Exhibit C** | **Historical Cartographic OCR Benchmark Report (Fase 2)** | `docs/FASE2_OCR_BENCHMARK_REPORT.md` & `reports/ocr_benchmark_results.json` | Demonstrates original algorithmic innovation (`HistoricalMapOCR`: CLAHE + $0^\circ/90^\circ/270^\circ$ + Levenshtein) doubling confirmed ASTM hazard detections (**+100.0% yield gain**) and uncovering high-liability terms (`TANNERY`, `BOILER`, `ETHER`). |
| **Exhibit D** | **Coast-to-Coast 3-Region Validation & Active Learning Report (Fase 3)** | `docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md` & `reports/multicity_validation_summary.json` | Establishes national geographic transferability across **Pennsylvania (1891)**, **Texas (1911)**, and **California (1891–1917)** (**97 georeferenced liabilities**) plus **90.6% human annotation budget reduction** via Cross-Modal Active Learning. |
| **Exhibit E** | **Interactive 3-Region GIS Map & Flask Web Platform** | `reports/interactive_map.html`, `src/app.py`, `src/templates/index.html` | Tangible, live-functioning software overlaying historical liabilities on Esri Satellite imagery across 3 U.S. regions with instant RFC 7946 GeoJSON/CSV exports. |
| **Exhibit F** | **Production Docker Containerization & Multi-OS CI/CD Verification** | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `tests/` | Proves production engineering readiness: one-command Docker deployment (`/api/health`) and 6 parallel GitHub Actions runners (Ubuntu & Windows × Python 3.10–3.12) passing **33/33 automated unit tests**. |
| **Exhibit G** | **Immutable Git Version Control Audit Trail** | [github.com/raulcaminero/hazard-scan](https://github.com/raulcaminero/hazard-scan) | Cryptographically hashed, timestamped commit history proving autonomous end-to-end execution and technical leadership by the Petitioner. |
| **Exhibit H** | **Open-Source MIT License & Sole Authorship Declaration** | `LICENSE` | Establishes 100% independent authorship free of employer IP encumbrance, enabling barrier-free nationwide public adoption. |
| **Exhibit I** | **Federal Regulatory & Statutory Framework Nexus** | CERCLA § 101(35)(B), 40 CFR Part 312 (AAI Rule), ASTM E1527-21 | Anchors the Petitioner's technical endeavor directly in U.S. federal environmental protection law and national infrastructure policy. |

---

## 3. Legal Brief Argumentation Guide (*Matter of Dhanasar*)

### Prong 1: The Proposed Endeavor Has Both Substantial Merit and National Importance
* **Statutory Foundation:** Under CERCLA § 101(35)(B) and 40 CFR Part 312, commercial real estate and municipal redevelopment projects require "All Appropriate Inquiries" (AAI) compliant with ASTM E1527-21 to avoid strict environmental liability.
* **Suggested Brief Language:**
  > *"The Petitioner's endeavor directly addresses an urgent nationwide environmental and public-health challenge. Over 500,000 historical Sanborn maps document unregulated 19th- and early-20th-century industrial installations across 12,000 U.S. municipalities. Thousands of abandoned petroleum tanks, manufactured gas plants, and tanneries remain unrecorded beneath modern urban parcels, threatening municipal drinking-water aquifers with carcinogenic plumes. Rather than remaining limited to a single locality or employer, the Petitioner has already empirically validated coast-to-coast zero-shot performance across three major U.S. regions—the Northeast (Williamsport, Pennsylvania), the Gulf South (Beaumont, Texas Spindletop Basin), and the Pacific West Coast (Stockton, San Jose, and Petaluma, California)—geolocalizing 97 historical liabilities into ASTM-compliant GIS layers (Exhibits A, D, E). This work delivers broad national benefits in environmental safety, EPA Brownfields revitalization, and municipal infrastructure modernization."*

### Prong 2: The Petitioner is Well-Positioned to Advance the Proposed Endeavor
* **Evidentiary Foundation:** Exhibits A, B, C, D, E, F, and G supply verifiable, reproducible proof of execution—not a speculative plan.
* **Suggested Brief Language:**
  > *"The Petitioner possesses a rare, documented synthesis of deep learning engineering, historical document AI, geospatial software architecture, and environmental regulatory domain expertise. Unlike theoretical proposals, the Petitioner independently designed, trained, benchmarked, containerized, and continuously tested the complete production platform (Exhibits A–G). Specifically, the Petitioner achieved 64.9% mAP@50 on blind historical tank detection (outperforming classical baselines by +36.1 percentage points), engineered an original tri-orientation cartographic OCR subsystem that doubled ASTM hazard label recovery (+100.0% yield gain; Exhibit C), formulated a cross-modal Active Learning algorithm reducing human annotation costs by 90.6% (Exhibit D), and deployed production Docker infrastructure validated by 33/33 automated unit tests across Linux and Windows CI runners (Exhibit F). This verifiable record of autonomous technical achievement conclusively establishes that the Petitioner is exceptionally well-positioned to advance this endeavor."*

### Prong 3: On Balance, It Would Be Beneficial to the United States to Waive the Job Offer and Labor Certification Requirements
* **Labor Certification Impracticability:** The PERM labor certification process ties a worker to a single private corporate job description, whereas this endeavor delivers an open-source, non-proprietary public infrastructure tool designed for simultaneous adoption across all 50 states.
* **Suggested Brief Language:**
  > *"Requiring the Petitioner to obtain a labor certification for a single private employer would severely restrict the national public-interest reach of his work. By publishing Hazard-Scan v2.0 under a permissive open-source MIT license (Exhibit H) with one-command Docker deployment (Exhibit F), the Petitioner enables U.S. EPA grant recipients, state environmental protection agencies, municipal planning boards, and geotechnical engineering firms across all 50 states to deploy this technology immediately without commercial vendor lock-in. Given the urgent national need to accelerate brownfield reclamation and protect public water resources, waiving the job offer requirement clearly serves the national interest of the United States."*

---

## 4. Master Quantitative Metrics Summary for Petition & Recommendation Letters

| Performance Dimension | Verified Quantitative Metric | Legal & Evidentiary Significance |
| :--- | :---: | :--- |
| **YOLOv11 Blind Test Precision / Recall** | **$58.4\%$ $P$ / $63.2\%$ $R$** | High structural fidelity on completely unseen 1891 archival map sheets. |
| **YOLOv11 Mean Average Precision ($mAP@50$)** | **$64.9\%$** | Outperforms classical geometric baselines by **$+36.1$ percentage points**. |
| **HistoricalMapOCR Yield Improvement (Fase 2)** | **$+100.0\%$ relative gain** | Doubles confirmed ASTM hazard label detection (6 → 12) via CLAHE + tri-orientation + Levenshtein. |
| **Coast-to-Coast National Validation (Fase 3)** | **3 U.S. Regions · 97 Assets** | Verified across **PA (1891)**, **TX (1911 · 63 assets)**, and **CA (1891–1917 · 28 assets)**. |
| **Active Learning Annotation Savings (Fase 3)** | **$90.6\%$ (CA LoC) / $66.7\%$ (SF 1905)** | Enables economical scaling across 500,000+ national archival sheets + domain-shift detection. |
| **Geospatial Coordinate Accuracy (RMSE)** | **$0.00$ m (grid control)** | Produces directly actionable RFC 7946 GeoJSON / EPSG:4326 municipal GIS layers. |
| **Automated Software Verification (CI/CD)** | **33 / 33 Tests Passing** | Verified continuously on 6 multi-OS GitHub Actions runners (Ubuntu & Windows, Python 3.10–3.12). |
| **Deployment Turnaround** | **1-Command Docker Compose** | Immediate municipal deployability with `/api/health` readiness monitoring. |

---

## 5. Pre-Filing Verification Checklist

- [x] **Exhibit A (PDF v2.0):** `reports/Hazard_Scan_NIW_Academic_Preprint.pdf` compiled, visually verified (2 crisp pages, zero layout issues).
- [x] **Exhibit C (OCR Report):** `docs/FASE2_OCR_BENCHMARK_REPORT.md` & `reports/ocr_benchmark_results.json`.
- [x] **Exhibit D (3-Region & AL Report):** `docs/FASE3_MULTICITY_ACTIVE_LEARNING_REPORT.md` & `reports/multicity_validation_summary.json`.
- [x] **Exhibit E (3-Region Interactive GIS):** `reports/interactive_map.html` (PA · TX · CA) & `src/app.py`.
- [x] **Exhibit F (CI/CD & Docker):** `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, 33/33 unit tests passing.
- [x] **Exhibit G & H (GitHub & MIT License):** Synchronized publicly on `github.com/raulcaminero/hazard-scan` under `LICENSE`.
