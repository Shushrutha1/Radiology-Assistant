from typing import Dict, Any
from backend.app.agents.base_agent import BaseAgent
from backend.app.llm.llama_client import get_llama_client

class ReasoningAgent(BaseAgent):
    """
    Agent 4: Reasoning Agent
    Combines disease prediction, confidence score, image quality metrics, and RAG documents
    to synthesize a medically grounded explanation using Llama 3.
    """
    def __init__(self):
        super().__init__("Reasoning Agent")
        self.llama_client = get_llama_client()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - predicted_disease: string
            - confidence_score: float
            - retrieved_documents: list of dicts
            - image_quality_status: string
        """
        disease = inputs.get("predicted_disease")
        confidence = inputs.get("confidence_score")
        rag_docs = inputs.get("retrieved_documents", [])
        quality_status = inputs.get("image_quality_status", "PASSED")

        self.log(f"Synthesizing Llama 3 clinical reasoning for {disease} ({confidence*100:.1f}% confidence)...")

        reasoning_result = self.llama_client.generate_clinical_reasoning(
            predicted_disease=disease,
            confidence_score=confidence,
            rag_documents=rag_docs,
            image_quality_status=quality_status
        )

        self.log("Clinical reasoning synthesis complete.")
        return reasoning_result
