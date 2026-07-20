from typing import Dict, Any
from backend.app.agents.validation_agent import ValidationAgent
from backend.app.agents.detection_agent import DiseaseDetectionAgent
from backend.app.agents.retrieval_agent import RetrievalAgent
from backend.app.agents.reasoning_agent import ReasoningAgent
from backend.app.agents.report_agent import ReportGenerationAgent
from backend.app.agents.communication_agent import PatientCommunicationAgent
from backend.app.database.connection import SessionLocal
from backend.app.database.crud import create_prediction, create_report
from backend.app.utils.logger import logger

class RadiologyAgentOrchestrator:
    """
    Master Multi-Agent Orchestrator.
    Executes the 6-agent Radiology Diagnostic Workflow.
    """
    def __init__(self):
        self.validation_agent = ValidationAgent()
        self.detection_agent = DiseaseDetectionAgent()
        self.retrieval_agent = RetrievalAgent()
        self.reasoning_agent = ReasoningAgent()
        self.report_agent = ReportGenerationAgent()
        self.communication_agent = PatientCommunicationAgent()

    def process_xray(
        self,
        image_input,
        filename: str = "chest_xray.png",
        patient_id: str = "PAT-1001",
        image_save_path: str = ""
    ) -> Dict[str, Any]:
        """
        Executes full end-to-end agentic workflow:
        Validation -> Detection -> Confidence Check -> RAG Retrieval -> Reasoning -> Report Assembly -> DB Persistence
        """
        logger.info(f"=== AGENTIC AI WORKFLOW STARTED FOR PATIENT: {patient_id} ===")

        # Step 1: Quality & Format Validation
        val_res = self.validation_agent.execute({
            "image_input": image_input,
            "filename": filename
        })

        if not val_res.get("is_valid", False):
            logger.warning(f"Workflow stopped at Validation Agent: {val_res.get('issues')}")
            return {
                "success": False,
                "status": "FAILED",
                "validation_issues": val_res.get("issues"),
                "recommendation": val_res.get("recommendation")
            }

        # Step 2: Disease Detection & Grad-CAM
        det_res = self.detection_agent.execute({
            "image_input": image_input,
            "patient_id": patient_id
        })

        # Step 3: Confidence Score Evaluation
        confidence = det_res["confidence_score"]
        val_res = self.validation_agent.execute({
            "image_input": image_input,
            "filename": filename,
            "confidence_score": confidence
        })

        # Step 4: RAG Document Retrieval
        ret_res = self.retrieval_agent.execute({
            "predicted_disease": det_res["predicted_disease"],
            "top_k": 4
        })

        # Step 5: Llama 3 Clinical Reasoning
        reas_res = self.reasoning_agent.execute({
            "predicted_disease": det_res["predicted_disease"],
            "confidence_score": confidence,
            "retrieved_documents": ret_res["retrieved_documents"],
            "image_quality_status": val_res["status"]
        })

        # Step 6: Radiology Report Assembly
        report_data = self.report_agent.execute({
            "patient_id": patient_id,
            "predicted_disease": det_res["predicted_disease"],
            "confidence_score": confidence,
            "all_probabilities": det_res["all_probabilities"],
            "gradcam_path": det_res["gradcam_path"],
            "image_quality_status": val_res["status"],
            "reasoning_output": reas_res
        })

        # Step 7: Database Persistence
        db = SessionLocal()
        try:
            db_pred = create_prediction(
                db=db,
                patient_id=patient_id,
                image_path=image_save_path or filename,
                predicted_disease=det_res["predicted_disease"],
                confidence_score=confidence,
                all_probabilities=det_res["all_probabilities"],
                image_quality_status=val_res["status"],
                image_quality_details=val_res.get("metrics"),
                gradcam_path=det_res["gradcam_path"]
            )

            db_report = create_report(
                db=db,
                prediction_id=db_pred.id,
                patient_id=patient_id,
                predicted_disease=det_res["predicted_disease"],
                confidence_score=confidence,
                findings=report_data["findings"],
                clinical_summary=report_data["clinical_summary"],
                treatment_overview=report_data["treatment_overview"],
                precautions=report_data["precautions"],
                disclaimer=report_data["disclaimer"],
                medical_references=report_data["medical_references"],
                pdf_path=report_data.get("pdf_path")
            )

            report_data["prediction_id"] = db_pred.id
            report_data["report_id"] = db_report.id

            logger.info(f"=== AGENTIC AI WORKFLOW COMPLETED SUCCESSFULLY. Prediction ID: {db_pred.id} ===")
        except Exception as e:
            logger.error(f"Error persisting agentic workflow results to database: {e}")
            db.rollback()
        finally:
            db.close()

        return {
            "success": True,
            "status": val_res["status"],
            "report": report_data,
            "validation_metrics": val_res.get("metrics"),
            "validation_issues": val_res.get("issues")
        }

    def chat_with_patient(
        self,
        question: str,
        session_id: str,
        report_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes Patient Communication Agent chat response.
        """
        return self.communication_agent.execute({
            "question": question,
            "report_context": report_context
        })

_orchestrator_instance = None

def get_agent_orchestrator() -> RadiologyAgentOrchestrator:
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = RadiologyAgentOrchestrator()
    return _orchestrator_instance
