import numpy as np
import cv2
from PIL import Image
from backend.app.agents.orchestrator import get_agent_orchestrator

def test_full_6_agent_workflow():
    orchestrator = get_agent_orchestrator()
    synth_arr = np.uint8(np.random.normal(120, 25, (512, 512)))
    synth_img = Image.fromarray(cv2.cvtColor(synth_arr, cv2.COLOR_GRAY2RGB))

    res = orchestrator.process_xray(
        image_input=synth_img,
        filename="agent_test_xray.png",
        patient_id="PAT-TEST-AGENTS"
    )

    assert res["success"] is True
    assert "report" in res
    report = res["report"]
    assert report["patient_id"] == "PAT-TEST-AGENTS"
    assert "findings" in report
    assert "clinical_summary" in report
    assert "treatment_overview" in report
    assert "disclaimer" in report

def test_patient_communication_agent():
    orchestrator = get_agent_orchestrator()
    report_context = {
        "predicted_disease": "Pneumonia",
        "clinical_summary": "Pneumonia identified with consolidation."
    }
    chat_res = orchestrator.chat_with_patient(
        question="What is Pneumonia and what medicine is prescribed?",
        session_id="sess_test_123",
        report_context=report_context
    )

    assert "answer" in chat_res
    assert len(chat_res["answer"]) > 10
