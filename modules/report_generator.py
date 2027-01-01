
from pathlib import Path
from datetime import datetime
import pandas as pd
import html

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, PageBreak, Image, KeepTogether
)

REPORT_TITLE = "MINE BENCH FACTOR OF SAFETY PREDICTION AND OPTIMISATION"
SUBTITLE = "AI-Based Mine Bench Stability Prediction and Decision Support System"


def _safe_text(value):
    if value is None:
        return "Not available"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _normalise_sections(sections):
    return sections or []


def _abstract(report_data):
    return report_data.get(
        "abstract",
        "This project presents the development of an artificial "
        "intelligence-based mine bench Factor of Safety prediction "
        "and decision-support platform. The system integrates a "
        "trained machine learning regression pipeline with sensitivity "
        "analysis, SHAP-based explainability, AI-assisted interpretation "
        "and scenario-based optimisation. The work investigates the "
        "application of data-driven methods to mine bench stability "
        "assessment while recognising the need for independent "
        "geotechnical validation."
    )


def _set_cell_shading(cell, fill):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def _add_docx_table(document, table_data):
    df = (
        table_data.copy()
        if isinstance(table_data, pd.DataFrame)
        else pd.DataFrame(table_data)
    )

    if df.empty:
        return

    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, column in enumerate(df.columns):
        cell = table.rows[0].cells[i]
        cell.text = str(column)
        _set_cell_shading(cell, "D9EAF7")

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = _safe_text(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(8)
                    if row == table.rows[0]:
                        run.bold = True


def generate_docx_report(report_data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    for name in ["Heading 1", "Heading 2"]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(31, 78, 121)

    title = report_data.get("project_title", REPORT_TITLE)
    subtitle = report_data.get("subtitle", SUBTITLE)
    sections = _normalise_sections(report_data.get("sections"))

    # Cover page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(90)

    r = p.add_run(title.upper())
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(31, 78, 121)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(subtitle).font.size = Pt(14)

    for _ in range(3):
        doc.add_paragraph("")

    for label, key in [
        ("Prepared by", "author"),
        ("Institution", "institution"),
        ("Report date", "date")
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"{label}: ").bold = True
        p.add_run(_safe_text(report_data.get(key)))

    doc.add_page_break()

    # Abstract
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(_abstract(report_data))

    keywords = report_data.get(
        "keywords",
        "Mine bench stability; Factor of Safety; Machine learning; "
        "SHAP; Sensitivity analysis; Scenario optimisation"
    )
    p = doc.add_paragraph()
    p.add_run("Keywords: ").bold = True
    p.add_run(keywords)

    doc.add_page_break()

    # Contents
    doc.add_heading("Table of Contents", level=1)
    for i, item in enumerate(sections, 1):
        doc.add_paragraph(
            f"Chapter {i}: {item.get('title', 'Untitled')}"
        )

    doc.add_page_break()

    # Chapters
    for i, item in enumerate(sections, 1):
        doc.add_heading(
            f"CHAPTER {i}: {item.get('title', 'Untitled').upper()}",
            level=1
        )

        for paragraph in item.get("content", []):
            p = doc.add_paragraph(str(paragraph))
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        for bullet in item.get("bullets", []):
            doc.add_paragraph(str(bullet), style="List Bullet")

        for table_data in item.get("tables", []):
            _add_docx_table(doc, table_data)

        for figure in item.get("figures", []):
            if isinstance(figure, dict):
                fp = Path(figure["path"])
                caption = figure.get("caption", "")
            else:
                fp = Path(figure)
                caption = ""

            if fp.exists():
                doc.add_picture(str(fp), width=Inches(6.0))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

                if caption:
                    cap = doc.add_paragraph(caption)
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in cap.runs:
                        run.italic = True

    # References
    doc.add_page_break()
    doc.add_heading("References", level=1)

    references = report_data.get("references", [])
    if references:
        for reference in references:
            doc.add_paragraph(str(reference), style="List Number")
    else:
        doc.add_paragraph(
            "References should be added after verification of the "
            "dataset provenance, software documentation, model "
            "methodology and geotechnical literature used in the study."
        )

    # Footer and page number field
    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run("Mine Bench FOS AI Prediction System | Page ")

        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)

    doc.save(str(output_path))
    return str(output_path)


def _pdf_table(df):
    data = [[str(c) for c in df.columns]]

    for _, row in df.iterrows():
        data.append([_safe_text(v) for v in row])

    table = Table(data, repeatRows=1, hAlign="LEFT")

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
    ]))

    return table


def generate_pdf_report(report_data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.65 * inch
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="AcademicTitle",
        fontName="Times-Bold",
        fontSize=20,
        leading=27,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F4E79"),
        spaceAfter=20
    ))

    styles.add(ParagraphStyle(
        name="AcademicBody",
        fontName="Times-Roman",
        fontSize=10.5,
        leading=16,
        alignment=TA_JUSTIFY,
        spaceAfter=9
    ))

    styles.add(ParagraphStyle(
        name="AcademicHeading",
        fontName="Times-Bold",
        fontSize=14,
        leading=19,
        textColor=colors.HexColor("#1F4E79"),
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    ))

    styles.add(ParagraphStyle(
        name="AcademicSmall",
        fontName="Times-Roman",
        fontSize=9,
        leading=12,
        alignment=TA_LEFT
    ))

    story = []
    title = html.escape(str(report_data.get("project_title", REPORT_TITLE)))
    subtitle = html.escape(str(report_data.get("subtitle", SUBTITLE)))
    sections = _normalise_sections(report_data.get("sections"))

    # Cover
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph(title, styles["AcademicTitle"]))
    story.append(Paragraph(subtitle, styles["AcademicBody"]))
    story.append(Spacer(1, 0.6 * inch))

    for label, key in [
        ("Prepared by", "author"),
        ("Institution", "institution"),
        ("Report date", "date")
    ]:
        story.append(Paragraph(
            f"<b>{label}:</b> {html.escape(_safe_text(report_data.get(key)))}",
            styles["AcademicBody"]
        ))

    story.append(PageBreak())

    # Abstract
    story.append(Paragraph("ABSTRACT", styles["AcademicHeading"]))
    story.append(Paragraph(
        html.escape(_abstract(report_data)),
        styles["AcademicBody"]
    ))

    story.append(Paragraph(
        "<b>Keywords:</b> " + html.escape(str(report_data.get(
            "keywords",
            "Mine bench stability; Factor of Safety; Machine learning; "
            "SHAP; Sensitivity analysis; Scenario optimisation"
        ))),
        styles["AcademicBody"]
    ))

    story.append(PageBreak())

    # Contents
    story.append(Paragraph("TABLE OF CONTENTS", styles["AcademicHeading"]))

    for i, item in enumerate(sections, 1):
        story.append(Paragraph(
            f"Chapter {i}: {html.escape(str(item.get('title', 'Untitled')))}",
            styles["AcademicBody"]
        ))

    story.append(PageBreak())

    # Main chapters
    for i, item in enumerate(sections, 1):
        heading = (
            f"CHAPTER {i}: "
            f"{html.escape(str(item.get('title', 'Untitled')).upper())}"
        )

        story.append(Paragraph(heading, styles["AcademicHeading"]))

        for paragraph in item.get("content", []):
            story.append(Paragraph(
                html.escape(str(paragraph)),
                styles["AcademicBody"]
            ))

        for bullet in item.get("bullets", []):
            story.append(Paragraph(
                "&#8226; " + html.escape(str(bullet)),
                styles["AcademicBody"]
            ))

        for table_data in item.get("tables", []):
            df = (
                table_data.copy()
                if isinstance(table_data, pd.DataFrame)
                else pd.DataFrame(table_data)
            )

            if not df.empty:
                story.append(_pdf_table(df))
                story.append(Spacer(1, 10))

        for figure in item.get("figures", []):
            if isinstance(figure, dict):
                fp = Path(figure["path"])
                caption = figure.get("caption", "")
            else:
                fp = Path(figure)
                caption = ""

            if fp.exists():
                story.append(Image(
                    str(fp),
                    width=6.0 * inch,
                    height=3.6 * inch,
                    kind="proportional"
                ))

                if caption:
                    story.append(Paragraph(
                        caption,
                        styles["Italic"]
                    ))
                    story.append(Spacer(1, 8))

    # References
    story.append(PageBreak())
    story.append(Paragraph("REFERENCES", styles["AcademicHeading"]))

    references = report_data.get("references", [])
    if references:
        for i, reference in enumerate(references, 1):
            story.append(Paragraph(
                f"{i}. {html.escape(str(reference))}",
                styles["AcademicBody"]
            ))
    else:
        story.append(Paragraph(
            "References should be added after verification of the "
            "dataset provenance, software documentation, model "
            "methodology and geotechnical literature used in the study.",
            styles["AcademicBody"]
        ))

    def page_footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.drawString(
            0.65 * inch, 0.35 * inch,
            "Mine Bench FOS AI Prediction System"
        )
        canvas.drawRightString(
            A4[0] - 0.65 * inch, 0.35 * inch,
            f"Page {document.page}"
        )
        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=page_footer,
        onLaterPages=page_footer
    )

    return str(output_path)
