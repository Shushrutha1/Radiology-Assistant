import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.app.config import settings
from backend.app.database.init_db import seed_database
from backend.app.api.routes import router as api_router
from backend.app.utils.logger import logger

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-grade Agentic AI Radiology Assistant for Chest X-Ray Disease Detection with Llama 3 & FAISS RAG."
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure static media directories exist
os.makedirs(settings.UPLOADS_DIR, exist_ok=True)
os.makedirs(settings.REPORTS_DIR, exist_ok=True)

frontend_dir = settings.FRONTEND_DIR
os.makedirs(frontend_dir, exist_ok=True)

# Mount static files
app.mount("/static/uploads", StaticFiles(directory=str(settings.UPLOADS_DIR)), name="uploads")
app.mount("/static/reports", StaticFiles(directory=str(settings.REPORTS_DIR)), name="reports")
app.mount("/static/frontend", StaticFiles(directory=str(frontend_dir)), name="frontend")

# Include REST API routes
app.include_router(api_router)

@app.on_event("startup")
def on_startup():
    logger.info("Initializing Agentic AI Radiology Assistant Server...")
    seed_database()
    logger.info("FastAPI Server startup initialization complete.")

@app.get("/")
def serve_index():
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "title": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "Online",
        "docs_url": "/docs",
        "api_v1": settings.API_V1_STR
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
