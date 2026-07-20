from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class ImageValidationResponse(BaseModel):
    is_valid: bool
    status: str
    issues: List[str]
    recommendation: str
    metrics: Dict[str, Any]

class PredictionResponse(BaseModel):
    prediction_id: str
    patient_id: str
    predicted_disease: str
    confidence_score: float
    confidence_percentage: str
    all_probabilities: Dict[str, float]
    image_quality_status: str
    gradcam_path: Optional[str] = None
    image_url: Optional[str] = None
    gradcam_url: Optional[str] = None

class ReportResponse(BaseModel):
    report_id: str
    prediction_id: str
    patient_id: str
    created_at: str
    predicted_disease: str
    confidence_score: float
    confidence_percentage: str
    findings: str
    clinical_summary: str
    treatment_overview: str
    precautions: str
    disclaimer: str
    medical_references: List[str]
    pdf_url: Optional[str] = None
    gradcam_url: Optional[str] = None

class ChatRequest(BaseModel):
    question: str = Field(..., example="What medication is used for pneumonia?")
    session_id: str = Field(..., example="sess_123456")
    patient_id: Optional[str] = None
    report_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[str]
    created_at: str

class AdminStatsResponse(BaseModel):
    total_predictions: int
    total_reports: int
    total_users: int
    total_documents: int
    disease_distribution: Dict[str, int]
    quality_status_distribution: Dict[str, int]
