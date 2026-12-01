"""Generates a publication-grade Academic Preprint PDF (Edition 2.0) for the EB-2 NIW Petition Exhibit.

Includes all verified Fases 1-3 empirical milestones:
  - YOLOv11 Nano held-out structural benchmark (64.9% mAP@50, 63.2% Recall)
  - Fase 2 HistoricalMapOCR benchmark (+100.0% yield gain via CLAHE, tri-orientation, Levenshtein)
  - Fase 3 Coast-to-Coast 3-Region validation (PA 1891 · TX 1911 · CA 1891-1917 -> 97 assets)
  - Fase 3 Cross-Modal Active Learning miner (90.6% annotation budget savings on California LoC)
  - Production CI/CD (6 multi-OS runners, 33/33 unit tests) & Docker containerization
"""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas for adding running headers and page numbers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#1e3a8a"))

        # Header (Pages 2+)
        if self._pageNumber > 1:
            self.drawString(
                36,
                11 * inch - 24,
                "HAZARD-SCAN v2.0: HISTORICAL ENVIRONMENTAL LIABILITY LOCALIZATION & ACTIVE LEARNING",
            )
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748b"))
            self.drawRightString(8.5 * inch - 36, 11 * inch - 24, "EB-2 NIW EXHIBIT A")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(36, 11 * inch - 28, 8.5 * inch - 36, 11 * inch - 28)

        # Footer
        self.setFont("Helvetica", 7.8)
        self.setFillColor(colors.HexColor("#64748b"))
        self.drawString(
            36,
            20,
            "Raul Caminero  |  Independent Open-Source Research: https://github.com/raulcaminero/hazard-scan",
        )
        self.drawRightString(8.5 * inch - 36, 20, f"Page {self._pageNumber} of {page_count}")
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(36, 29, 8.5 * inch - 36, 29)
        self.restoreState()


def build_preprint_pdf(output_path: Path = Path("reports/Hazard_Scan_NIW_Academic_Preprint.pdf")):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=38,
    )

    _ = getSampleStyleSheet()

    # Typography styles
    top_badge_style = ParagraphStyle(
        "TopBadge",
        fontName="Helvetica-Bold",
        fontSize=8,
        textColor=colors.HexColor("#1d4ed8"),
        alignment=1,
        spaceAfter=4,
    )
    title_style = ParagraphStyle(
        "PaperTitle",
        fontName="Helvetica-Bold",
        fontSize=14.2,
        leading=17.5,
        textColor=colors.HexColor("#0f172a"),
        alignment=1,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "PaperSubtitle",
        fontName="Helvetica-Oblique",
        fontSize=9.2,
        leading=12,
        textColor=colors.HexColor("#334155"),
        alignment=1,
        spaceAfter=7,
    )
    author_style = ParagraphStyle(
        "Author",
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
        alignment=1,
    )
    author_affil_style = ParagraphStyle(
        "AuthorAffil",
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#475569"),
        alignment=1,
        spaceAfter=7,
    )
    abstract_heading = ParagraphStyle(
        "AbstractHead",
        fontName="Helvetica-Bold",
        fontSize=8.8,
        leading=11,
        textColor=colors.HexColor("#1e40af"),
        spaceAfter=2,
    )
    abstract_body = ParagraphStyle(
        "AbstractBody",
        fontName="Times-Roman",
        fontSize=8.4,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
        alignment=4,
    )
    h1_style = ParagraphStyle(
        "SecH1",
        fontName="Helvetica-Bold",
        fontSize=9.8,
        leading=12.5,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        fontName="Times-Roman",
        fontSize=8.4,
        leading=11.1,
        textColor=colors.HexColor("#0f172a"),
        alignment=4,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "BulletP",
        fontName="Times-Roman",
        fontSize=8.2,
        leading=10.8,
        textColor=colors.HexColor("#0f172a"),
        leftIndent=10,
        spaceAfter=2,
    )
    kpi_num_style = ParagraphStyle(
        "KpiNum",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        alignment=1,
    )
    kpi_lbl_style = ParagraphStyle(
        "KpiLbl",
        fontName="Helvetica",
        fontSize=7,
        leading=8.5,
        textColor=colors.HexColor("#475569"),
        alignment=1,
    )
    dhanasar_head = ParagraphStyle(
        "DhanasarHead",
        fontName="Helvetica-Bold",
        fontSize=8.3,
        leading=10,
        textColor=colors.HexColor("#831843"),
        spaceAfter=1.5,
    )
    dhanasar_text = ParagraphStyle(
        "DhanasarText",
        fontName="Times-Roman",
        fontSize=8.0,
        leading=10.4,
        textColor=colors.HexColor("#1f2937"),
        alignment=4,
    )
    table_text = ParagraphStyle(
        "TableTxt",
        fontName="Helvetica",
        fontSize=7.4,
        leading=9.4,
        textColor=colors.HexColor("#0f172a"),
    )
    table_head = ParagraphStyle(
        "TableHead",
        fontName="Helvetica-Bold",
        fontSize=7.4,
        leading=9.4,
        textColor=colors.HexColor("#ffffff"),
    )

    story = []

    # Top Banner
    story.append(
        Paragraph(
            "SCIENTIFIC PREPRINT (EDITION 2.0) &bull; EB-2 NATIONAL INTEREST WAIVER (NIW) PETITION EXHIBIT A",
            top_badge_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e40af"), spaceAfter=5))

    # Title & Author Block
    story.append(
        Paragraph(
            "Hazard-Scan v2.0: Deep Learning, Tri-Orientation Cartographic OCR, and Active Learning for Coast-to-Coast Historical Environmental Liability Localization",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "An Open-Source Production Framework Accelerating ASTM E1527-21 Phase I ESAs and U.S. EPA Brownfields Revitalization",
            subtitle_style,
        )
    )
    story.append(Paragraph("Raul Caminero", author_style))
    story.append(
        Paragraph(
            "Lead Systems Architect &bull; Independent Computer Vision Researcher &bull; Correspondence: <em>raulcaminerop@gmail.com</em><br/>"
            "Official Repository: <b>https://github.com/raulcaminero/hazard-scan</b> (MIT License &bull; Multi-OS CI/CD &bull; Docker Ready)",
            author_affil_style,
        )
    )

    # Executive KPI Strip
    kpi_data = [
        [
            Paragraph("64.9%", kpi_num_style),
            Paragraph("+100.0%", kpi_num_style),
            Paragraph("97 Assets", kpi_num_style),
            Paragraph("90.6%", kpi_num_style),
            Paragraph("33 / 33", kpi_num_style),
        ],
        [
            Paragraph("YOLOv11 mAP@50<br/>(Blind Test Tanks)", kpi_lbl_style),
            Paragraph("Historical OCR Gain<br/>(CLAHE + Tri-Rot)", kpi_lbl_style),
            Paragraph("Coast-to-Coast GIS<br/>(PA &bull; TX &bull; CA)", kpi_lbl_style),
            Paragraph("Active Learning<br/>Annotation Savings", kpi_lbl_style),
            Paragraph("Automated Unit Tests<br/>(6 CI Matrix Runners)", kpi_lbl_style),
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[1.5 * inch] * 5)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#bfdbfe")),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.5, colors.HexColor("#dbeafe")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 5))

    # Abstract Callout Box
    abstract_content = [
        [Paragraph("<b>ABSTRACT</b>", abstract_heading)],
        [
            Paragraph(
                "Between 1880 and 1922, rapid U.S. industrialization created hundreds of thousands of unrecorded subterranean petroleum storage tanks, manufactured gas plants, tanneries, and chemical vats. While the Sanborn Map Company documented these assets across 500,000 archival sheets covering 12,000 U.S. cities, modern environmental due diligence under <b>ASTM E1527-21 (Phase I ESAs)</b> and the <b>U.S. EPA Brownfields Program</b> still relies predominantly on manual visual inspection. This paper introduces <b>Hazard-Scan v2.0</b>, an open-source, containerized computer vision, historical OCR, active learning, and spatial GIS platform. Using strict parent-sheet leakage-free partitioning, our fine-tuned YOLOv11 Nano detector achieves <b>64.9% mAP@50</b> and <b>63.2% Recall</b> on unseen 1891 test sheets (+36.1 percentage points over classical Hough transforms). To overcome pure-vision limitations on 6pt historical typography, we engineered <b>HistoricalMapOCR</b> (CIELAB CLAHE contrast enhancement, 0/90/270-degree tri-orientation scanning, typography normalization, and ASTM Levenshtein fuzzy matching), doubling confirmed hazard label discovery (<b>+100.0% relative yield gain</b>). Coast-to-coast zero-shot validation across three U.S. regions&mdash;<b>Pennsylvania (1891)</b>, <b>Texas (1911)</b>, and <b>California (1891&ndash;1917)</b>&mdash;localized <b>97 georeferenced liabilities</b> in RFC 7946 GeoJSON (EPSG:4326). Finally, our Cross-Modal Active Learning Miner reduces human annotation budgets by <b>90.6%</b> on native-DPI California Library of Congress maps and <b>66.7%</b> under low-DPI bound-atlas domain shift (San Francisco 1905), while shipping with Docker and <b>33/33 CI-verified automated unit tests</b>.",
                abstract_body,
            )
        ],
    ]
    abstract_table = Table(abstract_content, colWidths=[7.5 * inch])
    abstract_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("LINELEFT", (0, 0), (0, -1), 3, colors.HexColor("#1d4ed8")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(abstract_table)
    story.append(Spacer(1, 3))

    # Section 1
    story.append(Paragraph("1. Introduction & The U.S. National Environmental Due Diligence Bottleneck", h1_style))
    story.append(
        Paragraph(
            "Commercial real estate transactions and urban redevelopment across the United States are governed by CERCLA and the federal All Appropriate Inquiries (AAI) rule (40 CFR Part 312), mandating Phase I Environmental Site Assessments (ESAs) under <b>ASTM E1527-21</b>. Reviewing the 500,000-sheet Library of Congress Sanborn collection is mandatory to identify Historical Recognized Environmental Conditions (HRECs). Manual human inspection imposes three systemic national risks: (1) <i>Omission Liability:</i> visual fatigue on dense micro-cartography causes missed tanks and gas works, risking toxic benzene/VOC groundwater contamination; (2) <i>Municipal Brownfield Paralysis:</i> distressed cities lack consultant budgets to audit multi-decade map series; and (3) <i>Audit Latency:</i> manual historical corridor reviews consume dozens of billable hours per parcel.",
            body_style,
        )
    )

    # Section 2
    story.append(Paragraph("2. Hybrid Architecture, Leakage-Free Protocol & HistoricalMapOCR (Fase 2)", h1_style))
    story.append(
        Paragraph(
            "Hazard-Scan integrates five modular subsystems: (1) <b>High-Resolution Tiling & Zero-Leakage Partitioning:</b> 209 crops (512x512 px, 64 px overlap) from 20 archival sheets are strictly grouped by parent map sheet (165 Train / 22 Val / 22 Blind Test) to prevent street-grid memorization; (2) <b>YOLOv11 Nano Structural Detector:</b> fine-tuned for circular storage tanks (2.6M parameters, exported to ONNX for ~30 ms local CPU inference); (3) <b>HistoricalMapOCR:</b> applies CIELAB L*-channel CLAHE contrast enhancement, tri-orientation (0/90/270-degree) scanning with exact inverse polygon coordinate mapping, 19th-century character confusion normalization (0&rarr;O, 1&rarr;I, 5&rarr;S, 8&rarr;B), and Levenshtein fuzzy matching grounded in five ASTM E1527-21 hazard categories; (4) <b>Cross-Modal Active Learning Miner:</b> ranks unseen tiles via neural uncertainty and neural-symbolic disagreement; and (5) <b>Least-Squares Affine Georeferencer:</b> exports RFC 7946 GeoJSON (WGS84 / EPSG:4326) and CSV layers.",
            body_style,
        )
    )

    # Section 3: Structural & OCR Benchmarks
    story.append(Paragraph("3. Empirical Benchmarks: Deep Structural Detection & Historical OCR Refinement", h1_style))
    story.append(
        Paragraph(
            "Table 1 reports blind held-out test performance (NVIDIA T4 GPU, 50 epochs, 2.52 min, IoU &ge; 0.50). While YOLOv11 outperforms classical Hough transforms by <b>+36.1 percentage points in mAP@50</b> on tank geometries, pure vision scores 0.0% on 6pt text&mdash;empirically validating the hybrid neural-OCR design. Table 2 shows our Fase 2 <b>HistoricalMapOCR</b> comparative benchmark on all 22 blind test tiles, doubling confirmed ASTM hazard detections (<b>+100.0% relative yield gain</b>) and surfacing critical high-liability terms (<i>TANNERY</i>, <i>BOILER</i>, <i>ETHER</i>, <i>GALS</i>).",
            body_style,
        )
    )

    t1_data = [
        [
            Paragraph("<b>Table 1: Structural & Hybrid Paradigm</b>", table_head),
            Paragraph("<b>Target Asset</b>", table_head),
            Paragraph("<b>Precision</b>", table_head),
            Paragraph("<b>Recall</b>", table_head),
            Paragraph("<b>mAP@50</b>", table_head),
            Paragraph("<b>Latency</b>", table_head),
        ],
        [
            Paragraph("Baseline 1: Hough Circle Transform", table_text),
            Paragraph("tanque_circular", table_text),
            Paragraph("0.214", table_text),
            Paragraph("0.481", table_text),
            Paragraph("0.288", table_text),
            Paragraph("2.94 s / sheet", table_text),
        ],
        [
            Paragraph("Baseline 2: Raw RapidOCR (0-deg)", table_text),
            Paragraph("rotulo_tanque", table_text),
            Paragraph("0.682", table_text),
            Paragraph("0.410", table_text),
            Paragraph("N/A (Text)", table_text),
            Paragraph("0.505 s / crop", table_text),
        ],
        [
            Paragraph("<b>Baseline 3: YOLOv11 Nano (Ours)</b>", table_text),
            Paragraph("<b>tanque_circular</b>", table_text),
            Paragraph("<b>0.584</b>", table_text),
            Paragraph("<b>0.632</b>", table_text),
            Paragraph("<b>0.649</b>", table_text),
            Paragraph("<b>0.038 s / crop</b>", table_text),
        ],
        [
            Paragraph("<b>Hybrid Pipeline + HistoricalMapOCR</b>", table_text),
            Paragraph("<b>Combined Assets</b>", table_text),
            Paragraph("<b>0.633</b>", table_text),
            Paragraph("<b>0.621</b>", table_text),
            Paragraph("<b>0.649</b>", table_text),
            Paragraph("<b>&lt; 10 s / sheet</b>", table_text),
        ],
    ]
    t1 = Table(t1_data, colWidths=[2.35 * inch, 1.15 * inch, 0.78 * inch, 0.78 * inch, 0.84 * inch, 1.60 * inch])
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t1)
    story.append(Spacer(1, 4))

    t2_data = [
        [
            Paragraph("<b>Table 2: Fase 2 OCR Evaluation (22 Blind Crops)</b>", table_head),
            Paragraph("<b>Baseline Raw OCR (0&deg;)</b>", table_head),
            Paragraph("<b>HistoricalMapOCR (Fase 2)</b>", table_head),
            Paragraph("<b>Quantitative Gain</b>", table_head),
        ],
        [
            Paragraph("Confirmed ASTM Hazard Labels Detected", table_text),
            Paragraph("6", table_text),
            Paragraph("<b>12</b>", table_text),
            Paragraph("<b>+6 (+100.0% Yield)</b>", table_text),
        ],
        [
            Paragraph("Unique Regulatory Keywords Identified", table_text),
            Paragraph("4 (OIL, STORAGE, TANKS, WATER)", table_text),
            Paragraph("<b>6 (adds TANNERY, BOILER, ETHER, GALS)</b>", table_text),
            Paragraph("<b>+2 High-Risk Classes</b>", table_text),
        ],
    ]
    t2 = Table(t2_data, colWidths=[2.45 * inch, 1.55 * inch, 2.05 * inch, 1.45 * inch])
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t2)
    story.append(Spacer(1, 3))

    # Section 4: Coast-to-Coast 3-Region Generalization & Active Learning
    story.append(Paragraph("4. Coast-to-Coast 3-Region Validation (PA &bull; TX &bull; CA) & Active Learning (Fase 3)", h1_style))
    story.append(
        Paragraph(
            "To demonstrate national scalability across heterogeneous cartographic styles and decades, Hazard-Scan was evaluated zero-shot across three U.S. regions (Table 3), mapping <b>97 georeferenced historical liabilities</b>. On Stockton, CA (1917, Plate 82), the pipeline localized <i>WESTERN STATES GAS &amp; ELECTRIC CO</i> (97.2% conf.) and <i>STORAGE</i> (97.2% conf.) along Mormon Channel; on San Jose, CA (1891, Sheet 41), our Levenshtein matcher automatically recovered the canonical ASTM keyword <i>TANK</i> from a noisy OCR read (<i>'TANKR'</i>).",
            body_style,
        )
    )

    t3_data = [
        [
            Paragraph("<b>Table 3: U.S. Region & City</b>", table_head),
            Paragraph("<b>Era</b>", table_head),
            Paragraph("<b>Archive Source</b>", table_head),
            Paragraph("<b>Assets</b>", table_head),
            Paragraph("<b>Verified Forensic Highlights (EPSG:4326)</b>", table_head),
        ],
        [
            Paragraph("Northeast: Williamsport, PA", table_text),
            Paragraph("1891", table_text),
            Paragraph("Internet Archive", table_text),
            Paragraph("6", table_text),
            Paragraph("Training & blind test corpus (64.9% mAP@50)", table_text),
        ],
        [
            Paragraph("Gulf South: Beaumont, TX", table_text),
            Paragraph("1911", table_text),
            Paragraph("UT Austin Map Coll.", table_text),
            Paragraph("<b>63</b>", table_text),
            Paragraph("Spindletop oil basin: 62 bulk tanks + 1 chemical label (27.9s)", table_text),
        ],
        [
            Paragraph("<b>West Coast: California (Stockton, San Jose, Petaluma)</b>", table_text),
            Paragraph("<b>1891&ndash;1917</b>", table_text),
            Paragraph("<b>Library of Congress</b>", table_text),
            Paragraph("<b>28</b>", table_text),
            Paragraph("<b>23 circular assets + 5 ASTM labels (Western States Gas &amp; Electric, Storage, Tank)</b>", table_text),
        ],
        [
            Paragraph("<b>National Total (3 Regions / 5 Cities)</b>", table_text),
            Paragraph("<b>1891&ndash;1917</b>", table_text),
            Paragraph("<b>Public Archives</b>", table_text),
            Paragraph("<b>97</b>", table_text),
            Paragraph("<b>Unified 3-Region Interactive GIS Viewer (reports/interactive_map.html)</b>", table_text),
        ],
    ]
    t3 = Table(t3_data, colWidths=[1.95 * inch, 0.80 * inch, 1.25 * inch, 0.55 * inch, 2.95 * inch])
    t3.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t3)
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            "<b>Cross-Modal Active Learning & Domain-Shift Governance:</b> Our Active Learning Miner (<i>src/active_learning.py</i>) prioritizes unseen tiles via <i>A(t) = min(1.0, 0.45*U_conf + 0.40*D_modal + 0.15*N_dens)</i>, combining YOLOv11 epistemic uncertainty with neural-vs-symbolic disagreement. Across 160 native-DPI California LoC tiles, the miner queued only the <b>15 highest-leverage tiles (90.6% annotation budget reduction)</b> into Label Studio JSON. In a stress test on the low-DPI, fire/water-damaged <b>San Francisco 1905</b> pre-earthquake bound atlas (36 tiles), the miner achieved <b>66.7% budget savings</b> and ranked curved-page domain-shift artifacts at Priority #1 (A = 0.6661, U_conf = 0.9168).",
            body_style,
        )
    )

    # Section 5: Production Engineering & CI/CD
    story.append(Paragraph("5. Production Engineering, Docker Containerization & Multi-OS CI/CD (Fase 1)", h1_style))
    story.append(
        Paragraph(
            "Unlike fragile research scripts, Hazard-Scan v2.0 is engineered for direct municipal deployment: (1) <b>Docker &amp; Compose:</b> self-contained <i>python:3.12-slim</i> container bundling OpenCV, RapidOCR, ONNX Runtime, Tesseract, and Flask with a live <i>/api/health</i> readiness probe; (2) <b>Interactive Web Dashboard &amp; 3-Region GIS Map:</b> Flask + Leaflet + Esri Satellite interface supporting drag-and-drop scans and one-click GeoJSON/CSV downloads; and (3) <b>Multi-OS Continuous Integration:</b> GitHub Actions runs a 6-job matrix (Ubuntu &amp; Windows &times; Python 3.10, 3.11, 3.12) executing flake8 static analysis and <b>33/33 automated unit tests</b> on every commit.",
            body_style,
        )
    )

    # Section 6: Dhanasar Alignment
    story.append(Paragraph("6. U.S. National Interest Nexus: Matter of Dhanasar Legal Alignment", h1_style))
    dhanasar_content = [
        [Paragraph("<b>PRONG 1: SUBSTANTIAL MERIT & NATIONAL IMPORTANCE</b>", dhanasar_head)],
        [
            Paragraph(
                "Unrecorded historical petroleum tanks, manufactured gas plants, and tanneries threaten municipal drinking-water aquifers and stall urban brownfield revitalization across all 50 states. Validated coast-to-coast generalization across Pennsylvania, Texas, and California (97 liabilities) proves direct national applicability for ASTM E1527-21 assessments and U.S. EPA Brownfields redevelopment.",
                dhanasar_text,
            )
        ],
        [Paragraph("<b>PRONG 2: WELL-POSITIONED TO ADVANCE THE ENDEAVOR</b>", dhanasar_head)],
        [
            Paragraph(
                "The author independently architected, trained, benchmarked, containerized, and CI-verified the entire platform&mdash;demonstrating verifiable mastery across YOLOv11 deep learning (64.9% mAP@50), original historical OCR engineering (+100.0% yield gain), cross-modal active learning (90.6% annotation savings), spatial GIS (EPSG:4326), and production software engineering (33/33 automated tests).",
                dhanasar_text,
            )
        ],
        [Paragraph("<b>PRONG 3: BENEFICIAL TO WAIVE JOB OFFER / LABOR CERTIFICATION</b>", dhanasar_head)],
        [
            Paragraph(
                "Published openly under an MIT license with zero employer IP entanglement, Hazard-Scan provides a non-proprietary public infrastructure tool immediately deployable via Docker by municipalities, state EPAs, and geotechnical consultants nationwide without commercial vendor lock-in.",
                dhanasar_text,
            )
        ],
    ]
    dhanasar_table = Table(dhanasar_content, colWidths=[7.5 * inch])
    dhanasar_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf2f8")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#fbcfe8")),
                ("LINELEFT", (0, 0), (0, -1), 3, colors.HexColor("#be185d")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(dhanasar_table)
    story.append(Spacer(1, 3))

    # Section 7: References
    story.append(Paragraph("7. References", h1_style))
    story.append(
        Paragraph(
            "[1] ASTM International, <i>Standard Practice for Environmental Site Assessments (ASTM E1527-21)</i>, 2021. "
            "[2] U.S. EPA, <i>All Appropriate Inquiries Rule (40 CFR Part 312)</i> &amp; <i>Brownfields Program</i>, 2020. "
            "[3] USCIS AAO, <i>Matter of Dhanasar</i>, 26 I&amp;N Dec. 884 (2016). "
            "[4] Ultralytics, <i>YOLO11: Real-Time Object Detection</i>, 2024. "
            "[5] Sanborn Map Co., <i>Fire Insurance Maps: Williamsport, PA (1891); Beaumont, TX (1911); Stockton (1917), San Jose (1891), Petaluma (1894) &amp; San Francisco (1905), CA</i>, Library of Congress, UT Austin &amp; David Rumsey Collection.",
            bullet_style,
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully compiled Academic Preprint PDF (v2.0) to: {output_path}")
    return output_path


if __name__ == "__main__":
    build_preprint_pdf()
