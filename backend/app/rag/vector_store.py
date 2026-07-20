import os
import json
import numpy as np
from typing import List, Dict, Any
from backend.app.config import settings
from backend.app.rag.embeddings import get_embedding_encoder
from backend.app.rag.knowledge_base import load_and_chunk_medical_knowledge
from backend.app.utils.logger import logger

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu package not found. Using built-in Vector Similarity Index.")

class FAISSVectorStore:
    """
    Vector Store using FAISS for indexing medical knowledge chunks and retrieving top-K relevant documents.
    """
    def __init__(self):
        self.encoder = get_embedding_encoder()
        self.dimension = self.encoder.dimension
        self.index_dir = settings.FAISS_INDEX_DIR
        self.index_path = os.path.join(self.index_dir, "medical_faiss.index")
        self.metadata_path = os.path.join(self.index_dir, "metadata.json")
        
        self.index = None
        self.chunks_metadata: List[Dict[str, Any]] = []
        
        self._initialize_index()

    def _initialize_index(self):
        """Loads index from disk or builds a new one from medical documents."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self.load_index()
        else:
            self.build_index()

    def build_index(self):
        """Builds vector index from database medical documents."""
        logger.info("Building new FAISS Vector Index from database medical documents...")
        chunks = load_and_chunk_medical_knowledge()
        if not chunks:
            logger.warning("No medical knowledge chunks found to index.")
            return

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.encoder.encode(texts)

        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dimension) # Inner product = cosine similarity on normalized vectors
            self.index.add(embeddings)
        else:
            self.index = embeddings # Store numpy matrix for exact cosine search

        self.chunks_metadata = chunks
        self.save_index()
        logger.info(f"Successfully built FAISS vector index with {len(chunks)} document chunks.")

    def save_index(self):
        """Saves vector index and metadata to disk."""
        try:
            if FAISS_AVAILABLE and self.index is not None:
                faiss.write_index(self.index, self.index_path)
            
            with open(self.metadata_path, "w", encoding="utf-8") as f:
                json.dump(self.chunks_metadata, f, indent=2)
            logger.info("FAISS index and metadata saved to disk.")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    def load_index(self):
        """Loads vector index and metadata from disk."""
        try:
            if FAISS_AVAILABLE and os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.chunks_metadata = json.load(f)
            logger.info(f"Loaded FAISS vector index with {len(self.chunks_metadata)} entries.")
        except Exception as e:
            logger.error(f"Failed to load FAISS index ({e}). Rebuilding...")
            self.build_index()

    def search(
        self,
        query: str,
        top_k: int = 4,
        disease_filter: str = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top-K most relevant medical knowledge chunks matching the query.
        Optionally filters by disease name.
        """
        if not self.chunks_metadata:
            return []

        query_vector = self.encoder.encode([query])

        if FAISS_AVAILABLE and self.index is not None:
            # Search top 3*top_k to allow disease filtering
            k_search = min(top_k * 4, self.index.ntotal)
            scores, indices = self.index.search(query_vector, k_search)
            scores = scores[0]
            indices = indices[0]
        else:
            # Vector dot product matrix multiplication
            sims = np.dot(self.index, query_vector[0])
            indices = np.argsort(sims)[::-1][:top_k * 4]
            scores = sims[indices]

        results = []
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self.chunks_metadata):
                continue
            meta = self.chunks_metadata[idx]

            # Apply optional disease filter
            if disease_filter and disease_filter.lower() not in meta.get("disease_name", "").lower():
                continue

            result_item = {
                "score": round(float(score), 4),
                "disease_name": meta.get("disease_name"),
                "title": meta.get("title"),
                "category": meta.get("category"),
                "content": meta.get("text"),
                "source_reference": meta.get("source_reference")
            }
            results.append(result_item)
            if len(results) >= top_k:
                break

        return results

_vector_store_instance = None

def get_vector_store() -> FAISSVectorStore:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = FAISSVectorStore()
    return _vector_store_instance
