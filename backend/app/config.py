import os
from pathlib import Path
try:
    from pydantic_settings import BaseSettings
except ImportError:
    try:
        from pydantic import BaseSettings
    except ImportError:
        from pydantic import BaseModel as BaseSettings

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent

class Settings(BaseSettings):
    PROJECT_NAME: str = "Agentic AI Radiology Assistant"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Paths
    BASE_DIR: Path = BASE_DIR
    ROOT_DIR: Path = ROOT_DIR
    FRONTEND_DIR: Path = ROOT_DIR / "frontend"
    DATA_DIR: Path = BASE_DIR / "data"
    MEDICAL_DOCS_DIR: Path = BASE_DIR / "data" / "medical_docs"
    FAISS_INDEX_DIR: Path = BASE_DIR / "data" / "faiss_index"
    MODEL_WEIGHTS_DIR: Path = BASE_DIR / "data" / "weights"
    REPORTS_DIR: Path = BASE_DIR / "data" / "generated_reports"
    UPLOADS_DIR: Path = BASE_DIR / "data" / "uploads"
    
    # Database
    DATABASE_URL: str = f"sqlite:///{BASE_DIR}/database.db"
    
    # AI Models & Settings
    CLASSIFIER_MODEL_NAME: str = "densenet121"
    NUM_CLASSES: int = 8
    DISEASES: list = [
        "Atelectasis",
        "Cardiomegaly",
        "Lung Cancer",
        "Pleural Effusion",
        "Pneumonia",
        "Pneumothorax",
        "Pulmonary Edema",
        "Tuberculosis"
    ]
    
    # RAG & Embeddings
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    FAISS_TOP_K: int = 4
    
    # LLM Settings (Ollama / HuggingFace / Fallback Engine)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "mock") # "ollama", "huggingface", or "mock"
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3:8b-instruct-q4_0")
    HUGGINGFACE_API_KEY: str = os.getenv("HUGGINGFACE_API_KEY", "")

    class Config:
        case_sensitive = True

settings = Settings()

# Ensure directories exist
for path in [
    settings.DATA_DIR,
    settings.MEDICAL_DOCS_DIR,
    settings.FAISS_INDEX_DIR,
    settings.MODEL_WEIGHTS_DIR,
    settings.REPORTS_DIR,
    settings.UPLOADS_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)

