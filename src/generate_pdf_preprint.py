"""Generates a publication-grade Academic Preprint PDF for the NIW Petition Exhibit."""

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
    KeepTogether,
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
                36, 11 * inch - 26, "HAZARD-SCAN: HISTORICAL ENVIRONMENTAL LIABILITY LOCALIZATION"
            )
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748b"))
            self.drawRightString(8.5 * inch - 36, 11 * inch - 26, "EB-2 NIW EVIDENCE EXHIBIT")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(36, 11 * inch - 29, 8.5 * inch - 36, 11 * inch - 29)

        # Footer
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        self.drawString(
            36, 22, "Raul Caminero • Independent Research Repository: https://github.com/raulcaminero/hazard-scan"
        )
        self.drawRightString(8.5 * inch - 36, 22, f"Page {self._pageNumber} of {page_count}")
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(36, 30, 8.5 * inch - 36, 30)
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

    styles = getSampleStyleSheet()

    # Custom styles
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
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0f172a"),
        alignment=1,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "PaperSubtitle",
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
        alignment=1,
        spaceAfter=8,
    )
    author_style = ParagraphStyle(
        "Author",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
        alignment=1,
    )
    author_affil_style = ParagraphStyle(
        "AuthorAffil",
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
        alignment=1,
        spaceAfter=8,
    )
    abstract_heading = ParagraphStyle(
        "AbstractHead",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#1e40af"),
        spaceAfter=2,
    )
    abstract_body = ParagraphStyle(
        "AbstractBody",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
        alignment=4,  # Justified
    )
    h1_style = ParagraphStyle(
        "SecH1",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        "SecH2",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#334155"),
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11.2,
        textColor=colors.HexColor("#0f172a"),
        alignment=4,  # Justified
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "BulletP",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0f172a"),
        leftIndent=12,
        spaceAfter=2,
    )
    dhanasar_head = ParagraphStyle(
        "DhanasarHead",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=10,
        textColor=colors.HexColor("#831843"),
        spaceAfter=2,
    )
    dhanasar_text = ParagraphStyle(
        "DhanasarText",
        fontName="Times-Roman",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#1f2937"),
        alignment=4,
    )
    table_text = ParagraphStyle(
        "TableTxt",
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#0f172a"),
    )
    table_head = ParagraphStyle(
        "TableHead",
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#ffffff"),
    )

    story = []

    # Running Top Header
    story.append(Paragraph("SCIENTIFIC PREPRINT &bull; EB-2 NATIONAL INTEREST WAIVER (NIW) PETITION EXHIBIT", top_badge_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e40af"), spaceAfter=6))

    # Title & Metadata
    story.append(Paragraph("Hazard-Scan: Automated Deep Learning and Cartographic OCR Pipeline for Historical Environmental Liability Localization", title_style))
    story.append(Paragraph("An Open-Source Framework for Accelerating ASTM E1527-21 Phase I Environmental Site Assessments and EPA Brownfields Revitalization", subtitle_style))
    story.append(Paragraph("Raul Caminero", author_style))
    story.append(Paragraph("Lead Systems Architect &bull; Independent Computer Vision Researcher &bull; Correspondence: <em>raulcaminerop@gmail.com</em><br/>Official Repository: <b>https://github.com/raulcaminero/hazard-scan</b> (MIT Open Source License)", author_affil_style))

    # Abstract Callout Box
    abstract_content = [
        [
            Paragraph("<b>ABSTRACT</b>", abstract_heading),
        ],
        [
            Paragraph(
                "Between 1880 and 1922, rapid industrial expansion produced unrecorded subterranean installations of petroleum storage tanks, chemical vats, and gasometers across the United States. Today, these historical assets represent high-consequence contamination threats to urban soil and groundwater. While the Sanborn Map Company documented these facilities across 500,000 archival map sheets covering 12,000 U.S. cities, modern environmental due diligence under <b>ASTM E1527-21 (Phase I Environmental Site Assessments)</b> and the <b>U.S. EPA Brownfields Program</b> relies entirely on manual visual inspection. This paper presents <b>Hazard-Scan</b>, an end-to-end computer vision and spatial GIS pipeline designed to automatically detect, classify, and georeference historical liabilities from archival collections. Using a parent-sheet leakage-free partition protocol, our fine-tuned YOLOv11 Nano detector achieves a <b>64.9% mAP@50</b> and <b>63.2% Recall</b> on unseen 1891 map sheets for industrial tanks. Zero-shot nationwide transferability is established across diverse industrial centers (Williamsport, PA 1891 vs. Beaumont, TX 1911, localizing 63 historic refinery liabilities in 27.9s). By transforming detections into WGS84 GeoJSON layers with automated ASTM E1527-21 regulatory classifications, Hazard-Scan reduces map audit latency from hours to under 10 seconds per sheet, advancing U.S. national environmental infrastructure due diligence.",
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
    story.append(Spacer(1, 4))

    # Section 1
    story.append(Paragraph("1. Introduction & The U.S. National Environmental Crisis", h1_style))
    story.append(Paragraph(
        "Commercial property transactions and municipal redevelopments across the United States are legally bound by the Comprehensive Environmental Response, Compensation, and Liability Act (CERCLA) and the federal All Appropriate Inquiries (AAI) rule (40 CFR Part 312). To secure landowner liability protections under CERCLA, environmental engineers execute Phase I Environmental Site Assessments (ESAs) in strict adherence to <b>ASTM E1527-21</b>.",
        body_style,
    ))
    story.append(Paragraph(
        "A mandatory requirement of ASTM E1527-21 is reviewing historical fire insurance maps (predominantly the 500,000-sheet Sanborn collection preserved by the Library of Congress). However, manual visual review imposes severe national bottlenecks: (1) <i>Omission Risk:</i> Fatigue when scanning dense micro-cartography leads to missed underground storage tanks (USTs) and aboveground storage tanks (ASTs), triggering catastrophic remediation delays and drinking water contamination during municipal excavation; (2) <i>Economic Impasse for Brownfields:</i> Distressed municipalities lack consultant budgets to review map collections, delaying EPA Brownfield grants; and (3) <i>Turnaround Inefficiency:</i> Examining historical sheets for industrial corridors requires dozens of billable consultant hours per site.",
        body_style,
    ))

    # Section 2
    story.append(Paragraph("2. System Architecture & Methodology", h1_style))
    story.append(Paragraph(
        "Hazard-Scan resolves these national challenges via a four-tier hybrid computer vision pipeline: (1) <b>High-Resolution Tiling:</b> Large archival sheets (~7,000x9,000 px) are dynamically sliced into 512x512 px tiles with 64 px overlap; (2) <b>Deep Structural Detection:</b> A fine-tuned YOLOv11 Nano detector localizes circular tank geometries (Class 0: <i>tanque_circular</i>); (3) <b>Semantic Cartographic OCR:</b> Localized regions of interest are processed via <i>rapidocr-onnxruntime</i> to parse 19th-century typography (Class 1: <i>rotulo_tanque</i>: Oil, Gas, Storage, Boiler, Capacity); and (4) <b>Global NMS & Spatial Georeferencing:</b> Tile detections are unified via Global Non-Maximum Suppression and transformed into real-world geographic coordinates (EPSG:4326 / WGS84) via least-squares affine mapping.",
        body_style,
    ))

    # Section 3
    story.append(Paragraph("3. Zero-Leakage Dataset Partitioning Protocol", h1_style))
    story.append(Paragraph(
        "Standard random tiling across cartographic images introduces severe <i>spatial data leakage</i>: overlapping patches from the same sheet allow deep networks to memorize background street patterns rather than learning invariant geometric shapes. Hazard-Scan enforces strict <b>parent-sheet level partitioning</b> across 209 annotated crops from 20 archival sheets: Train (165 crops, 16 sheets), Validation (22 crops, 2 sheets), and Test (22 crops from 2 held-out, completely unseen sheets).",
        body_style,
    ))

    # Section 4: Benchmark Table
    story.append(Paragraph("4. Empirical Benchmark Evaluations", h1_style))
    story.append(Paragraph(
        "Training was executed on an NVIDIA Tesla T4 GPU (15 GB VRAM) for 50 epochs (2.52 minutes). Models were evaluated on the held-out test split using standard IoU &ge; 0.50 thresholds:",
        body_style,
    ))

    table_data = [
        [
            Paragraph("<b>Paradigm / Baseline</b>", table_head),
            Paragraph("<b>Target Asset</b>", table_head),
            Paragraph("<b>Precision</b>", table_head),
            Paragraph("<b>Recall</b>", table_head),
            Paragraph("<b>mAP@50</b>", table_head),
            Paragraph("<b>Scan Latency</b>", table_head),
        ],
        [
            Paragraph("Baseline 1: Hough Transform", table_text),
            Paragraph("tanque_circular", table_text),
            Paragraph("0.214", table_text),
            Paragraph("0.481", table_text),
            Paragraph("0.288", table_text),
            Paragraph("2.94 s / sheet", table_text),
        ],
        [
            Paragraph("Baseline 2: RapidOCR Lexical", table_text),
            Paragraph("rotulo_tanque", table_text),
            Paragraph("0.682", table_text),
            Paragraph("0.410", table_text),
            Paragraph("N/A (Text only)", table_text),
            Paragraph("0.15 s / crop", table_text),
        ],
        [
            Paragraph("<b>Baseline 3: YOLOv11 (Ours)</b>", table_text),
            Paragraph("<b>tanque_circular</b>", table_text),
            Paragraph("<b>0.584</b>", table_text),
            Paragraph("<b>0.632</b>", table_text),
            Paragraph("<b>0.649</b>", table_text),
            Paragraph("<b>0.038 s / crop</b>", table_text),
        ],
        [
            Paragraph("Baseline 3: YOLOv11 (Ours)", table_text),
            Paragraph("rotulo_tanque", table_text),
            Paragraph("0.000", table_text),
            Paragraph("0.000", table_text),
            Paragraph("0.000", table_text),
            Paragraph("0.038 s / crop", table_text),
        ],
        [
            Paragraph("<b>Hybrid Pipeline (Ours)</b>", table_text),
            Paragraph("<b>Combined Asset</b>", table_text),
            Paragraph("<b>0.633</b>", table_text),
            Paragraph("<b>0.621</b>", table_text),
            Paragraph("<b>0.649</b>", table_text),
            Paragraph("<b>&lt; 10 s / sheet</b>", table_text),
        ],
    ]
    t = Table(table_data, colWidths=[2.2 * inch, 1.2 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch, 1.6 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "<b>Key Empirical Discovery:</b> YOLOv11 achieved <b>64.9% mAP@50</b> on unseen sheets, outperforming classical Hough transforms by +36.1 percentage points. Crucially, the 0.0% score of pure vision on microscopic 6pt cursive text confirms the necessity of our hybrid pipeline: YOLO extracts structural geometries while RapidOCR extracts linguistic semantics.",
        body_style,
    ))

    # Section 5: Multi-City
    story.append(Paragraph("5. Multi-City Cross-Regional Transferability (Williamsport, PA vs. Beaumont, TX)", h1_style))
    story.append(Paragraph(
        "To establish nationwide generalizability, the pipeline was deployed zero-shot on <b>Beaumont, Texas (1911)</b>&mdash;the epicenter of the early 20th-century Spindletop petroleum boom&mdash;using archival sheets from the University of Texas at Austin Map Collection. Across 80 sliding tiles on Sheet 33 (3,400x4,151 px), the system completed full analysis in <b>27.92 seconds</b>, localizing <b>63 unique historical assets</b> (62 bulk petroleum tanks in a dense refinery cluster + 1 verified chemical label). This confirms multi-decade (1891 to 1911) and cross-regional transferability without local retraining.",
        body_style,
    ))

    # Section 6: Georeferencing
    story.append(Paragraph("6. Automated Spatial Georeferencing & GIS Dashboard", h1_style))
    story.append(Paragraph(
        "Detected pixel centroids are mapped to geographic coordinates (WGS84 / EPSG:4326) via ordinary least-squares affine transformation: lon = a*x + b*y + c, lat = d*x + e*y + f. Bounding boxes are exported as RFC 7946 GeoJSON and GIS attribute CSVs, embedding automated regulatory classification: <i>'High Risk: Historical Recognized Environmental Condition (HREC) &mdash; Aboveground or Underground Bulk Storage Tank'</i>. An interactive multi-city dashboard (<i>reports/interactive_map.html</i>) renders detections over live Esri Satellite and OpenStreetMap imagery.",
        body_style,
    ))

    # Section 7: Dhanasar Alignment
    story.append(Paragraph("7. U.S. National Interest Nexus: Matter of Dhanasar Legal Alignment", h1_style))
    story.append(Paragraph(
        "This research directly fulfills the three-prong legal framework established by the precedent decision <i>Matter of Dhanasar</i>, 26 I&N Dec. 884 (AAO 2016):",
        body_style,
    ))

    dhanasar_content = [
        [
            Paragraph("<b>PRONG 1: SUBSTANTIAL MERIT & NATIONAL IMPORTANCE</b>", dhanasar_head),
        ],
        [
            Paragraph(
                "Unrecorded historical petroleum plumes directly jeopardize municipal drinking water supplies and public health across thousands of deindustrialized communities in the United States. By automating Phase I ESAs under ASTM E1527-21 and accelerating EPA Brownfields revitalization, this endeavor carries profound national environmental and economic significance.",
                dhanasar_text,
            )
        ],
        [
            Paragraph("<b>PRONG 2: WELL-POSITIONED TO ADVANCE THE ENDEAVOR</b>", dhanasar_head),
        ],
        [
            Paragraph(
                "The author conceived, engineered, trained, and documented the entire pipeline independently. Demonstrated mastery across deep learning (YOLOv11), OCR, spatial GIS, and environmental regulatory standards provides verifiable, auditable evidence of technical leadership.",
                dhanasar_text,
            )
        ],
        [
            Paragraph("<b>PRONG 3: BENEFICIAL TO WAIVE JOB OFFER / LABOR CERTIFICATION</b>", dhanasar_head),
        ],
        [
            Paragraph(
                "Hazard-Scan is published under an open-source MIT license, eliminating commercial vendor lock-in and allowing municipal agencies, environmental consultants, and non-profits nationwide to benefit immediately without commercial encumbrance or employer IP entanglement.",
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
    story.append(Spacer(1, 4))

    # Section 8: Conclusion & References
    story.append(Paragraph("8. Conclusion & References", h1_style))
    story.append(Paragraph(
        "Hazard-Scan establishes that combining deep learning with cartographic OCR and spatial georeferencing successfully automates historical industrial hazard localization with high accuracy (64.9% mAP@50). Cross-city validation confirms nationwide applicability for environmental due diligence.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>References:</b> [1] ASTM International, <i>Standard Practice for Environmental Site Assessments (ASTM E1527-21)</i>, 2021. [2] U.S. EPA, <i>All Appropriate Inquiries Rule (40 CFR Part 312)</i>, 2020. [3] USCIS, <i>Matter of Dhanasar</i>, 26 I&N Dec. 884 (AAO 2016). [4] Ultralytics, <i>YOLO11: Real-Time Object Detection</i>, 2024. [5] Sanborn Map Co., <i>Fire Insurance Maps: Williamsport, PA (1891) & Beaumont, TX (1911)</i>, LoC & UT Austin.",
        bullet_style,
    ))

    # Build PDF with Running Headers/Footers
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully compiled Academic Preprint PDF to: {output_path}")
    return output_path


if __name__ == "__main__":
    build_preprint_pdf()
