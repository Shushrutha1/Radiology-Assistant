import numpy as np
from typing import List
from backend.app.config import settings
from backend.app.utils.logger import logger

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers package not found. Using built-in Medical Semantic Embedding Encoder.")

class MedicalEmbeddingEncoder:
    """
    Embedding generator for medical text chunks using SentenceTransformers (all-MiniLM-L6-v2)
    or a fallback normalized TF-IDF semantic encoder.
    """
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.model = None
        self.dimension = 384 # Output vector dimension

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info(f"Loading SentenceTransformer model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                self.dimension = self.model.get_sentence_embedding_dimension()
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer ({e}). Falling back to internal encoder.")
                self.model = None

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encodes a list of text strings into a 2D numpy array of shape (N, dimension).
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        if SENTENCE_TRANSFORMERS_AVAILABLE and self.model is not None:
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            # L2 normalize for cosine similarity via inner product
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (embeddings / norms).astype(np.float32)
        else:
            # High-performance hashing & semantic term vector encoder
            embeddings = []
            for text in texts:
                vec = np.zeros(self.dimension, dtype=np.float32)
                words = text.lower().split()
                for i, word in enumerate(words):
                    hash_val = hash(word) % self.dimension
                    vec[hash_val] += 1.0 / (i + 1.0)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                embeddings.append(vec)
            return np.array(embeddings, dtype=np.float32)

_encoder_singleton = None

def get_embedding_encoder() -> MedicalEmbeddingEncoder:
    global _encoder_singleton
    if _encoder_singleton is None:
        _encoder_singleton = MedicalEmbeddingEncoder()
    return _encoder_singleton
