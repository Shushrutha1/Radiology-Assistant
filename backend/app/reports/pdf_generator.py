import os
from datetime import datetime
from typing import Dict, Any, Optional
from backend.app.config import settings
from backend.app.utils.logger import logger

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logger.warning("reportlab package not found. Using built-in PDF document formatter.")

class PDFReportGenerator:
    """
    Professional Medical Radiology Report PDF Generator using ReportLab.
    Produces print-ready clinical reports with branding, patient metadata,
    diagnosis, findings, treatments, disclaimers, and embedded Grad-CAM visuals.
    """
    def __init__(self):
        self.reports_dir = settings.REPORTS_DIR

    def generate_pdf(self, report_data: Dict[str, Any], filename_override: Optional[str] = None) -> str:
        """
        Generates a PDF file from report dictionary.
        Returns the absolute file path of the generated PDF.
        """
        report_id = report_data.get("report_id", f"REP-{datetime.now().strftime('%Y%m%d%H%M%S')}")
        filename = filename_override or f"radiology_report_{report_id}.pdf"
        output_path = os.path.join(self.reports_dir, filename)

        if REPORTLAB_AVAILABLE:
            return self._build_reportlab_pdf(report_data, output_path)
        else:
            return self._build_text_report(report_data, output_path)

    def _build_reportlab_pdf(self, report_data: Dict[str, Any], output_path: str) -> str:
        """Builds PDF document using ReportLab layout engine."""
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )

        styles = getSampleStyleSheet()
        
        # Custom Styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#0F172A')
        )
        subtitle_style = ParagraphStyle(
            'ReportSubTitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=12,
            textColor=colors.HexColor('#64748B')
        )
        section_heading = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=12,
            leading=14,
            textColor=colors.HexColor('#2563EB'),
            spaceBefore=12,
            spaceAfter=4
        )
        body_style = ParagraphStyle(
            'Body',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#1E293B')
        )
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#1E40AF')
        )

        story = []

        # 1. Header & Branding
        header_table_data = [
            [
                Paragraph("<b>RADAI AGENTIC RADIOLOGY</b><br/>Autonomous AI Diagnostic Report", title_style),
                Paragraph(f"<b>Date:</b> {report_data.get('created_at', datetime.now().strftime('%Y-%m-%d'))}<br/>"
                          f"<b>Patient ID:</b> {report_data.get('patient_id', 'PAT-UNKNOWN')}<br/>"
                          f"<b>Report ID:</b> {report_data.get('report_id', 'REP-001')}", subtitle_style)
            ]
        ]
        header_table = Table(header_table_data, colWidths=[330, 200])
        header_table.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
        ]))
        story.append(header_table)
        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#CBD5E1'), spaceAfter=15))

        # 2. Diagnostic Summary Box
        diag_disease = report_data.get("predicted_disease", "Chest Pathology")
        diag_conf = report_data.get("confidence_percentage", "90.0%")
        quality_stat = report_data.get("image_quality_status", "PASSED")

        summary_box_data = [
            [
                Paragraph(f"<b>Primary Diagnosis:</b> <font color='#2563EB' size=13><b>{diag_disease}</b></font>", body_style),
                Paragraph(f"<b>Confidence:</b> <b>{diag_conf}</b>", body_style),
                Paragraph(f"<b>Quality Check:</b> <b>{quality_stat}</b>", body_style)
            ]
        ]
        summary_table = Table(summary_box_data, colWidths=[230, 150, 150])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F5F9')),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#E2E8F0')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 15))

        # 3. Report Sections
        story.append(Paragraph("I. RADIOLOGICAL FINDINGS", section_heading))
        story.append(Paragraph(report_data.get("findings", "No detailed findings provided."), body_style))

        story.append(Paragraph("II. CLINICAL SUMMARY", section_heading))
        story.append(Paragraph(report_data.get("clinical_summary", "No clinical summary provided."), body_style))

        story.append(Paragraph("III. RECOMMENDED TREATMENT OVERVIEW", section_heading))
        story.append(Paragraph(report_data.get("treatment_overview", "Standard clinical consultation recommended."), body_style))

        story.append(Paragraph("IV. PRECAUTIONS & PATIENT GUIDANCE", section_heading))
        story.append(Paragraph(report_data.get("precautions", "Follow attending physician directives."), body_style))

        # 4. Embedded Grad-CAM image if available
        gradcam_path = report_data.get("gradcam_path")
        if gradcam_path and os.path.exists(gradcam_path):
            try:
                story.append(Spacer(1, 10))
                story.append(Paragraph("V. GRAD-CAM EXPLAINABILITY VISUALIZATION", section_heading))
                img = RLImage(gradcam_path, width=200, height=200)
                story.append(img)
            except Exception as e:
                logger.warning(f"Could not embed Grad-CAM image in PDF: {e}")

        # 5. References
        refs = report_data.get("medical_references", [])
        if refs:
            story.append(Paragraph("VI. EVIDENCE-BASED MEDICAL REFERENCES", section_heading))
            for ref in refs:
                story.append(Paragraph(f"• {ref}", body_style))

        # 6. Disclaimer
        story.append(Spacer(1, 15))
        disclaimer_text = report_data.get(
            "disclaimer",
            "AI DIAGNOSTIC DISCLAIMER: This automated radiology report is generated by Llama 3 and RAG algorithms for clinical decision support. It does not replace professional medical advice."
        )
        disclaimer_box = Table([[Paragraph(f"<b>DISCLAIMER:</b> {disclaimer_text}", disclaimer_style)]], colWidths=[530])
        disclaimer_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#EFF6FF')),
            ('BORDER', (0, 0), (-1, -1), 1, colors.HexColor('#BFDBFE')),
            ('PADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(disclaimer_box)

        # Build Document
        doc.build(story)
        logger.info(f"ReportLab PDF Radiology Report created successfully: {output_path}")
        return output_path

    def _build_text_report(self, report_data: Dict[str, Any], output_path: str) -> str:
        """Fallback printable formatted text report when ReportLab is not available."""
        txt_path = output_path.replace(".pdf", ".txt")
        content = f"""================================================================
           RADAI AGENTIC RADIOLOGY CLINICAL REPORT
================================================================
Date: {report_data.get('created_at', datetime.now().strftime('%Y-%m-%d'))}
Patient ID: {report_data.get('patient_id', 'PAT-UNKNOWN')}
Report ID: {report_data.get('report_id', 'REP-001')}

PRIMARY DIAGNOSIS: {report_data.get('predicted_disease', 'Pathology')}
CONFIDENCE: {report_data.get('confidence_percentage', '90.0%')}
QUALITY STATUS: {report_data.get('image_quality_status', 'PASSED')}

----------------------------------------------------------------
I. RADIOLOGICAL FINDINGS
----------------------------------------------------------------
{report_data.get('findings', '')}

----------------------------------------------------------------
II. CLINICAL SUMMARY
----------------------------------------------------------------
{report_data.get('clinical_summary', '')}

----------------------------------------------------------------
III. RECOMMENDED TREATMENT OVERVIEW
----------------------------------------------------------------
{report_data.get('treatment_overview', '')}

----------------------------------------------------------------
IV. PRECAUTIONS & PATIENT GUIDANCE
----------------------------------------------------------------
{report_data.get('precautions', '')}

----------------------------------------------------------------
V. MEDICAL REFERENCES
----------------------------------------------------------------
"""
        for ref in report_data.get("medical_references", []):
            content += f"- {ref}\n"

        content += f"\nDISCLAIMER:\n{report_data.get('disclaimer', '')}\n"

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Formatted text radiology report generated: {txt_path}")
        return txt_path

_pdf_generator_instance = None

def get_pdf_generator() -> PDFReportGenerator:
    global _pdf_generator_instance
    if _pdf_generator_instance is None:
        _pdf_generator_instance = PDFReportGenerator()
    return _pdf_generator_instance
