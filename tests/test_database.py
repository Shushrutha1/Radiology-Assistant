import pytest
from backend.app.database.connection import SessionLocal, init_database
from backend.app.database.crud import (
    create_user, get_user_by_username,
    create_prediction, get_prediction_by_id,
    create_report, get_report_by_id,
    create_medical_document, get_documents_by_disease
)

@pytest.fixture(scope="module")
def setup_db():
    init_database()
    db = SessionLocal()
    yield db
    db.close()

def test_user_crud(setup_db):
    db = setup_db
    username = "test_doctor_unit"
    user = create_user(db, username=username, email="test_unit@hospital.org", role="Radiologist")
    assert user.id is not None
    assert user.username == username
    
    fetched = get_user_by_username(db, username)
    assert fetched is not None
    assert fetched.email == "test_unit@hospital.org"

def test_prediction_and_report_crud(setup_db):
    db = setup_db
    pred = create_prediction(
        db=db,
        patient_id="PAT-TEST-001",
        image_path="/tmp/xray.png",
        predicted_disease="Pneumonia",
        confidence_score=0.95,
        all_probabilities={"Pneumonia": 0.95, "Tuberculosis": 0.05},
        image_quality_status="PASSED"
    )
    assert pred.id is not None
    assert pred.predicted_disease == "Pneumonia"

    rep = create_report(
        db=db,
        prediction_id=pred.id,
        patient_id="PAT-TEST-001",
        predicted_disease="Pneumonia",
        confidence_score=0.95,
        findings="Test findings",
        clinical_summary="Test summary",
        treatment_overview="Test treatment",
        precautions="Test precautions",
        disclaimer="Test disclaimer",
        medical_references=["WHO Reference 1"]
    )
    assert rep.id is not None
    assert rep.prediction_id == pred.id

    fetched_rep = get_report_by_id(db, rep.id)
    assert fetched_rep is not None
    assert fetched_rep.patient_id == "PAT-TEST-001"

def test_medical_document_crud(setup_db):
    db = setup_db
    doc = create_medical_document(
        db=db,
        disease_name="UnitTest Path",
        title="UnitTest Guide",
        category="Overview",
        content="UnitTest clinical content for verification."
    )
    assert doc.id is not None
    
    found = get_documents_by_disease(db, "UnitTest Path")
    assert len(found) >= 1
