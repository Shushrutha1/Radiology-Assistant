from datetime import datetime
from typing import Dict, Any
from backend.app.agents.base_agent import BaseAgent
from backend.app.reports.pdf_generator import get_pdf_generator

class ReportGenerationAgent(BaseAgent):
    """
    Agent 5: Report Generation Agent
    Assembles structured radiology report containing Patient ID, Date, Diagnosis, Confidence,
    Findings, Summary, Treatment, Precautions, Disclaimer, References, and generates PDF document.
    """
    def __init__(self):
        super().__init__("Report Generation Agent")
        self.pdf_generator = get_pdf_generator()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - patient_id: string
            - predicted_disease: string
            - confidence_score: float
            - all_probabilities: dict
            - gradcam_path: string
            - image_quality_status: string
            - reasoning_output: dict
        """
        patient_id = inputs.get("patient_id", f"PAT-{datetime.now().strftime('%Y%m%d%H%M%S')}")
        disease = inputs.get("predicted_disease")
        confidence = inputs.get("confidence_score")
        reasoning = inputs.get("reasoning_output", {})

        self.log(f"Assembling structured clinical radiology report for Patient: {patient_id}")

        report_payload = {
            "patient_id": patient_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_disease": disease,
            "confidence_score": round(confidence, 4),
            "confidence_percentage": f"{confidence * 100:.1f}%",
            "all_probabilities": inputs.get("all_probabilities", {}),
            "image_quality_status": inputs.get("image_quality_status", "PASSED"),
            "gradcam_path": inputs.get("gradcam_path"),
            "findings": reasoning.get("findings", ""),
            "clinical_summary": reasoning.get("clinical_summary", ""),
            "treatment_overview": reasoning.get("treatment_overview", ""),
            "precautions": reasoning.get("precautions", ""),
            "disclaimer": reasoning.get("disclaimer", ""),
            "medical_references": reasoning.get("medical_references", [])
        }

        # Generate printable PDF report
        try:
            pdf_path = self.pdf_generator.generate_pdf(report_payload)
            report_payload["pdf_path"] = pdf_path
            self.log(f"Radiology PDF generated: {pdf_path}")
        except Exception as e:
            self.log(f"PDF generation failed: {e}", level="warning")

        self.log("Radiology report assembly completed.")
        return report_payload
