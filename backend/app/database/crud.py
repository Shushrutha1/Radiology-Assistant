from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from backend.app.database.models import User, Prediction, Report, ChatHistory, MedicalDocument

# --- USER CRUD ---
def create_user(db: Session, username: str, email: str, role: str = "Radiologist") -> User:
    db_user = User(username=username, email=email, role=role)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

def get_user_by_username(db: Session, username: str) -> Optional[User]:
    return db.query(User).filter(User.username == username).first()

def get_all_users(db: Session) -> List[User]:
    return db.query(User).all()

# --- PREDICTION CRUD ---
def create_prediction(
    db: Session,
    patient_id: str,
    image_path: str,
    predicted_disease: str,
    confidence_score: float,
    all_probabilities: Dict[str, float],
    image_quality_status: str = "PASSED",
    image_quality_details: Optional[Dict[str, Any]] = None,
    gradcam_path: Optional[str] = None,
    user_id: Optional[int] = None
) -> Prediction:
    db_prediction = Prediction(
        user_id=user_id,
        patient_id=patient_id,
        image_path=image_path,
        image_quality_status=image_quality_status,
        image_quality_details=image_quality_details or {},
        predicted_disease=predicted_disease,
        confidence_score=confidence_score,
        all_probabilities=all_probabilities,
        gradcam_path=gradcam_path
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    return db_prediction

def get_prediction_by_id(db: Session, prediction_id: str) -> Optional[Prediction]:
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()

def get_predictions_list(db: Session, limit: int = 100) -> List[Prediction]:
    return db.query(Prediction).order_by(Prediction.created_at.desc()).limit(limit).all()

# --- REPORT CRUD ---
def create_report(
    db: Session,
    prediction_id: str,
    patient_id: str,
    predicted_disease: str,
    confidence_score: float,
    findings: str,
    clinical_summary: str,
    treatment_overview: str,
    precautions: str,
    disclaimer: str,
    medical_references: List[str],
    pdf_path: Optional[str] = None
) -> Report:
    db_report = Report(
        prediction_id=prediction_id,
        patient_id=patient_id,
        predicted_disease=predicted_disease,
        confidence_score=confidence_score,
        findings=findings,
        clinical_summary=clinical_summary,
        treatment_overview=treatment_overview,
        precautions=precautions,
        disclaimer=disclaimer,
        medical_references=medical_references,
        pdf_path=pdf_path
    )
    db.add(db_report)
    db.commit()
    db.refresh(db_report)
    return db_report

def get_report_by_id(db: Session, report_id: str) -> Optional[Report]:
    return db.query(Report).filter(Report.id == report_id).first()

def get_report_by_prediction_id(db: Session, prediction_id: str) -> Optional[Report]:
    return db.query(Report).filter(Report.prediction_id == prediction_id).first()

def get_all_reports(db: Session, limit: int = 100) -> List[Report]:
    return db.query(Report).order_by(Report.created_at.desc()).limit(limit).all()

# --- CHAT HISTORY CRUD ---
def add_chat_message(
    db: Session,
    session_id: str,
    sender: str,
    message: str,
    patient_id: Optional[str] = None,
    report_id: Optional[str] = None,
    retrieved_sources: Optional[List[Dict[str, Any]]] = None
) -> ChatHistory:
    db_chat = ChatHistory(
        session_id=session_id,
        patient_id=patient_id,
        report_id=report_id,
        sender=sender,
        message=message,
        retrieved_sources=retrieved_sources or []
    )
    db.add(db_chat)
    db.commit()
    db.refresh(db_chat)
    return db_chat

def get_chat_history(db: Session, session_id: str) -> List[ChatHistory]:
    return db.query(ChatHistory).filter(ChatHistory.session_id == session_id).order_by(ChatHistory.created_at.asc()).all()

# --- MEDICAL DOCUMENTS CRUD ---
def create_medical_document(
    db: Session,
    disease_name: str,
    title: str,
    category: str,
    content: str,
    source_reference: str = "WHO/NIH Medical Handbook"
) -> MedicalDocument:
    doc = MedicalDocument(
        disease_name=disease_name,
        title=title,
        category=category,
        content=content,
        source_reference=source_reference
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc

def get_documents_by_disease(db: Session, disease_name: str) -> List[MedicalDocument]:
    return db.query(MedicalDocument).filter(MedicalDocument.disease_name.ilike(f"%{disease_name}%")).all()

def get_all_medical_documents(db: Session) -> List[MedicalDocument]:
    return db.query(MedicalDocument).all()
