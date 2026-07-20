from typing import Dict, Any, List
from backend.app.agents.base_agent import BaseAgent
from backend.app.rag.vector_store import get_vector_store

class RetrievalAgent(BaseAgent):
    """
    Agent 3: Retrieval Agent
    Queries FAISS vector database to retrieve clinical knowledge documents covering disease overviews,
    causes, symptoms, severity, risk factors, medications, treatments, and references.
    """
    def __init__(self):
        super().__init__("Retrieval Agent")
        self.vector_store = get_vector_store()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - predicted_disease: string
            - top_k: optional int
        """
        disease = inputs.get("predicted_disease", "Chest X-Ray Pathology")
        top_k = inputs.get("top_k", 4)
        
        query = f"Clinical overview, causes, symptoms, severity, medication, treatment, and guidelines for {disease}"
        self.log(f"Retrieving top {top_k} grounded medical documents for '{disease}' via RAG...")

        retrieved_docs = self.vector_store.search(
            query=query,
            top_k=top_k,
            disease_filter=disease
        )

        # Fallback to general search if disease filter yields few results
        if len(retrieved_docs) < 2:
            self.log("Expanding search query without disease strict filtering...")
            extra_docs = self.vector_store.search(query=query, top_k=top_k)
            for d in extra_docs:
                if d not in retrieved_docs:
                    retrieved_docs.append(d)

        self.log(f"Successfully retrieved {len(retrieved_docs)} medical documents.")
        return {
            "retrieved_documents": retrieved_docs
        }
