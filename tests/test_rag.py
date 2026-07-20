from backend.app.rag.vector_store import get_vector_store
from backend.app.rag.embeddings import get_embedding_encoder

def test_embedding_encoder():
    encoder = get_embedding_encoder()
    vecs = encoder.encode(["Pneumonia symptoms and treatment", "Tuberculosis cavitation"])
    assert vecs.shape[0] == 2
    assert vecs.shape[1] == encoder.dimension

def test_faiss_vector_store():
    store = get_vector_store()
    assert len(store.chunks_metadata) > 0
    
    results = store.search("Pneumonia fever and cough treatment", top_k=3)
    assert len(results) > 0
    assert "content" in results[0]
    assert "score" in results[0]

def test_filtered_vector_store_search():
    store = get_vector_store()
    results = store.search("Apex cavity night sweats", top_k=2, disease_filter="Tuberculosis")
    if results:
        assert all(res["disease_name"].lower() == "tuberculosis" for res in results)
