from typing import Dict, Any
from backend.app.agents.base_agent import BaseAgent
from backend.app.llm.llama_client import get_llama_client
from backend.app.rag.vector_store import get_vector_store

class PatientCommunicationAgent(BaseAgent):
    """
    Agent 6: Patient Communication Agent
    Interactively answers patient follow-up questions in simple, reassuring language
    using report context and RAG documents.
    """
    def __init__(self):
        super().__init__("Patient Communication Agent")
        self.llama_client = get_llama_client()
        self.vector_store = get_vector_store()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - question: string
            - report_context: dict (predicted_disease, clinical_summary, etc.)
            - patient_id: optional string
        """
        question = inputs.get("question", "")
        report_context = inputs.get("report_context", {})
        predicted_disease = report_context.get("predicted_disease", "Chest Pathology")

        self.log(f"Processing patient query: '{question}' for diagnosis '{predicted_disease}'")

        # Retrieve relevant RAG context for the question
        rag_docs = self.vector_store.search(
            query=f"{predicted_disease} {question}",
            top_k=3,
            disease_filter=predicted_disease
        )

        response = self.llama_client.answer_patient_question(
            question=question,
            report_context=report_context,
            rag_documents=rag_docs
        )

        self.log("Patient response generated successfully.")
        return response
