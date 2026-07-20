from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_root_endpoint():
    res = client.get("/")
    assert res.status_code == 200

def test_admin_stats_endpoint():
    res = client.get("/api/v1/admin/stats")
    assert res.status_code == 200
    data = res.json()
    assert "total_predictions" in data
    assert "total_reports" in data
    assert "disease_distribution" in data

def test_history_endpoint():
    res = client.get("/api/v1/history")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

def test_admin_documents_endpoint():
    res = client.get("/api/v1/admin/documents")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

def test_chat_endpoint():
    payload = {
        "question": "What is Tuberculosis?",
        "session_id": "test_session_api"
    }
    res = client.post("/api/v1/chat", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "answer" in data
    assert data["session_id"] == "test_session_api"
