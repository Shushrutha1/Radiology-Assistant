import os
import shutil
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from PIL import Image

from backend.app.config import settings
from backend.app.database.connection import get_db
from backend.app.database.crud import (
    get_predictions_list, get_prediction_by_id,
    get_all_reports, get_report_by_id, get_report_by_prediction_id,
    get_all_users, get_all_medical_documents,
    add_chat_message, get_chat_history
)
from backend.app.image_validation.validator import get_image_validator
from backend.app.agents.orchestrator import get_agent_orchestrator
from backend.app.api.schemas import (
    ImageValidationResponse, PredictionResponse, ReportResponse,
    ChatRequest, ChatResponse, AdminStatsResponse
)
from backend.app.utils.logger import logger

router = APIRouter(prefix=settings.API_V1_STR)

@router.post("/upload", response_model=ImageValidationResponse)
async def upload_and_validate_image(
    file: UploadFile = File(...),
):
    """
    Uploads a Chest X-Ray image and performs automated image quality and format validation.
    """
    try:
        temp_path = os.path.join(settings.UPLOADS_DIR, f"temp_{file.filename}")
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        validator = get_image_validator()
        val_result = validator.validate(temp_path, filename=file.filename)
        return val_result
    except Exception as e:
        logger.error(f"Error handling upload: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process image: {str(e)}")

@router.post("/predict")
async def predict_disease_and_generate_report(
    file: UploadFile = File(...),
    patient_id: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """
    Primary Agentic Workflow Endpoint.
    Accepts Chest X-Ray upload, runs 6 AI Agents, persists diagnosis & returns report.
    """
    patient_id = patient_id or f"PAT-{datetime.now().strftime('%M%S')}"
    saved_filename = f"{patient_id}_{file.filename}"
    saved_path = os.path.join(settings.UPLOADS_DIR, saved_filename)

    try:
        with open(saved_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        orchestrator = get_agent_orchestrator()
        workflow_res = orchestrator.process_xray(
            image_input=saved_path,
            filename=file.filename,
            patient_id=patient_id,
            image_save_path=saved_path
        )

        if not workflow_res.get("success", False):
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Image failed quality validation check.",
                    "issues": workflow_res.get("validation_issues"),
                    "recommendation": workflow_res.get("recommendation")
                }
            )

        report = workflow_res["report"]
        # Format public media URLs
        gradcam_filename = os.path.basename(report.get("gradcam_path", ""))
        gradcam_url = f"/static/uploads/{gradcam_filename}" if gradcam_filename else None
        image_url = f"/static/uploads/{saved_filename}"

        report["image_url"] = image_url
        report["gradcam_url"] = gradcam_url

        return {
            "success": True,
            "status": workflow_res["status"],
            "report": report
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Workflow execution error: {e}")
        raise HTTPException(status_code=500, detail=f"Agentic workflow failed: {str(e)}")

@router.get("/report/{report_id}", response_model=ReportResponse)
def get_radiology_report(report_id: str, db: Session = Depends(get_db)):
    """
    Retrieves radiology report details by Report ID.
    """
    report = get_report_by_id(db, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")

    pred = get_prediction_by_id(db, report.prediction_id)
    gradcam_filename = os.path.basename(pred.gradcam_path) if pred and pred.gradcam_path else None
    pdf_filename = os.path.basename(report.pdf_path) if report.pdf_path else None

    return {
        "report_id": report.id,
        "prediction_id": report.prediction_id,
        "patient_id": report.patient_id,
        "created_at": report.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_disease": report.predicted_disease,
        "confidence_score": report.confidence_score,
        "confidence_percentage": f"{report.confidence_score * 100:.1f}%",
        "findings": report.findings,
        "clinical_summary": report.clinical_summary,
        "treatment_overview": report.treatment_overview,
        "precautions": report.precautions,
        "disclaimer": report.disclaimer,
        "medical_references": report.medical_references or [],
        "pdf_url": f"/static/reports/{pdf_filename}" if pdf_filename else None,
        "gradcam_url": f"/static/uploads/{gradcam_filename}" if gradcam_filename else None
    }

@router.post("/chat", response_model=ChatResponse)
def chat_with_assistant(payload: ChatRequest, db: Session = Depends(get_db)):
    """
    Patient Communication Agent Endpoint.
    Answers user follow-up questions using report context + RAG medical documents.
    """
    orchestrator = get_agent_orchestrator()

    # Load report context if report_id provided
    report_context = {}
    if payload.report_id:
        rep = get_report_by_id(db, payload.report_id)
        if rep:
            report_context = {
                "predicted_disease": rep.predicted_disease,
                "clinical_summary": rep.clinical_summary
            }

    # Save user message to DB
    add_chat_message(
        db=db,
        session_id=payload.session_id,
        sender="user",
        message=payload.question,
        patient_id=payload.patient_id,
        report_id=payload.report_id
    )

    # Execute Patient Communication Agent
    agent_resp = orchestrator.chat_with_patient(
        question=payload.question,
        session_id=payload.session_id,
        report_context=report_context
    )

    # Save assistant message to DB
    add_chat_message(
        db=db,
        session_id=payload.session_id,
        sender="assistant",
        message=agent_resp["answer"],
        patient_id=payload.patient_id,
        report_id=payload.report_id,
        retrieved_sources=agent_resp.get("sources")
    )

    return {
        "answer": agent_resp["answer"],
        "session_id": payload.session_id,
        "sources": agent_resp.get("sources", []),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

@router.get("/chat/history/{session_id}")
def get_chat_session_history(session_id: str, db: Session = Depends(get_db)):
    """
    Retrieves full chat message history for a given session.
    """
    messages = get_chat_history(db, session_id)
    return [
        {
            "id": msg.id,
            "sender": msg.sender,
            "message": msg.message,
            "sources": msg.retrieved_sources,
            "created_at": msg.created_at.strftime("%H:%M:%S")
        }
        for msg in messages
    ]

@router.get("/history")
def get_prediction_history(limit: int = 50, db: Session = Depends(get_db)):
    """
    Retrieves past predictions and reports history for dashboard viewing.
    """
    predictions = get_predictions_list(db, limit=limit)
    res = []
    for p in predictions:
        rep = get_report_by_prediction_id(db, p.id)
        image_filename = os.path.basename(p.image_path) if p.image_path else ""
        gradcam_filename = os.path.basename(p.gradcam_path) if p.gradcam_path else ""
        res.append({
            "prediction_id": p.id,
            "report_id": rep.id if rep else None,
            "patient_id": p.patient_id,
            "predicted_disease": p.predicted_disease,
            "confidence_percentage": f"{p.confidence_score * 100:.1f}%",
            "confidence_score": p.confidence_score,
            "image_quality_status": p.image_quality_status,
            "created_at": p.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "image_url": f"/static/uploads/{image_filename}" if image_filename else None,
            "gradcam_url": f"/static/uploads/{gradcam_filename}" if gradcam_filename else None
        })
    return res

@router.get("/admin/stats", response_model=AdminStatsResponse)
def get_admin_dashboard_stats(db: Session = Depends(get_db)):
    """
    Admin Analytics Endpoint.
    Returns aggregate stats on predictions, disease distributions, and quality metrics.
    """
    predictions = get_predictions_list(db, limit=1000)
    reports = get_all_reports(db, limit=1000)
    users = get_all_users(db)
    docs = get_all_medical_documents(db)

    disease_dist = {}
    quality_dist = {"PASSED": 0, "WARNING": 0, "FAILED": 0}

    for p in predictions:
        disease_dist[p.predicted_disease] = disease_dist.get(p.predicted_disease, 0) + 1
        q_stat = p.image_quality_status or "PASSED"
        quality_dist[q_stat] = quality_dist.get(q_stat, 0) + 1

    return {
        "total_predictions": len(predictions),
        "total_reports": len(reports),
        "total_users": len(users),
        "total_documents": len(docs),
        "disease_distribution": disease_dist,
        "quality_status_distribution": quality_dist
    }

@router.get("/admin/documents")
def get_medical_documents_list(db: Session = Depends(get_db)):
    """
    Returns all RAG medical knowledge documents for administrative view.
    """
    docs = get_all_medical_documents(db)
    return [
        {
            "id": d.id,
            "disease_name": d.disease_name,
            "title": d.title,
            "category": d.category,
            "source_reference": d.source_reference,
            "content": d.content
        }
        for d in docs
    ]
