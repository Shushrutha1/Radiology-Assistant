import uuid
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from backend.app.database.connection import Base

def generate_uuid() -> str:
    return str(uuid.uuid4())

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, nullable=False)
    role = Column(String(30), default="Radiologist") # Radiologist, Doctor, Patient, Admin
    created_at = Column(DateTime, default=datetime.utcnow)

    predictions = relationship("Prediction", back_populates="user")

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    patient_id = Column(String(50), index=True, nullable=False)
    image_path = Column(String(255), nullable=False)
    image_quality_status = Column(String(20), default="PASSED") # PASSED, WARNING, FAILED
    image_quality_details = Column(JSON, nullable=True)
    predicted_disease = Column(String(100), nullable=False)
    confidence_score = Column(Float, nullable=False)
    all_probabilities = Column(JSON, nullable=False)
    gradcam_path = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="predictions")
    report = relationship("Report", back_populates="prediction", uselist=False)

class Report(Base):
    __tablename__ = "reports"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    prediction_id = Column(String(36), ForeignKey("predictions.id"), nullable=False)
    patient_id = Column(String(50), index=True, nullable=False)
    predicted_disease = Column(String(100), nullable=False)
    confidence_score = Column(Float, nullable=False)
    findings = Column(Text, nullable=False)
    clinical_summary = Column(Text, nullable=False)
    treatment_overview = Column(Text, nullable=False)
    precautions = Column(Text, nullable=False)
    disclaimer = Column(Text, nullable=False)
    medical_references = Column(JSON, nullable=True)
    pdf_path = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    prediction = relationship("Prediction", back_populates="report")
    chat_histories = relationship("ChatHistory", back_populates="report")

class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False)
    patient_id = Column(String(50), nullable=True)
    report_id = Column(String(36), ForeignKey("reports.id"), nullable=True)
    sender = Column(String(20), nullable=False) # user or assistant
    message = Column(Text, nullable=False)
    retrieved_sources = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    report = relationship("Report", back_populates="chat_histories")

class MedicalDocument(Base):
    __tablename__ = "medical_documents"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    disease_name = Column(String(100), index=True, nullable=False)
    title = Column(String(255), nullable=False)
    category = Column(String(50), nullable=False) # Overview, Causes, Symptoms, Severity, Medication, Treatment, Prevention, References
    content = Column(Text, nullable=False)
    source_reference = Column(String(255), default="WHO/NIH Clinical Manuals")
    created_at = Column(DateTime, default=datetime.utcnow)
