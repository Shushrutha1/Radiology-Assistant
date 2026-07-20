from typing import List, Dict, Any
from backend.app.database.connection import SessionLocal
from backend.app.database.crud import get_all_medical_documents
from backend.app.utils.logger import logger

class DocumentChunker:
    """
    Chunks medical knowledge documents into optimal context windows for RAG retrieval.
    """
    def __init__(self, chunk_size: int = 350, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Splits a single document content into overlapping text chunks with preserved metadata.
        """
        content = doc_dict.get("content", "")
        if len(content) <= self.chunk_size:
            return [{
                "text": content,
                "disease_name": doc_dict.get("disease_name"),
                "title": doc_dict.get("title"),
                "category": doc_dict.get("category"),
                "source_reference": doc_dict.get("source_reference")
            }]

        chunks = []
        start = 0
        while start < len(content):
            end = start + self.chunk_size
            chunk_text = content[start:end]
            chunks.append({
                "text": chunk_text,
                "disease_name": doc_dict.get("disease_name"),
                "title": doc_dict.get("title"),
                "category": doc_dict.get("category"),
                "source_reference": doc_dict.get("source_reference")
            })
            start += (self.chunk_size - self.chunk_overlap)

        return chunks

def load_and_chunk_medical_knowledge() -> List[Dict[str, Any]]:
    """
    Retrieves all medical documents from database and returns processed chunk objects.
    """
    db = SessionLocal()
    chunker = DocumentChunker()
    all_chunks = []
    try:
        docs = get_all_medical_documents(db)
        for doc in docs:
            doc_dict = {
                "id": doc.id,
                "disease_name": doc.disease_name,
                "title": doc.title,
                "category": doc.category,
                "content": doc.content,
                "source_reference": doc.source_reference
            }
            chunks = chunker.chunk_document(doc_dict)
            all_chunks.extend(chunks)
        logger.info(f"Loaded {len(docs)} medical documents into {len(all_chunks)} chunks for vector indexing.")
    except Exception as e:
        logger.error(f"Error loading medical knowledge: {e}")
    finally:
        db.close()
    return all_chunks
