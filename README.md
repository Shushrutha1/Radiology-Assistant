# Agentic AI-Based Radiology Assistant for Disease Detection Using Chest X-Rays with Llama 3 and Retrieval-Augmented Generation (RAG)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![Llama 3](https://img.shields.io/badge/LLM-Llama%203%20Instruct-0467DF.svg)](https://ollama.ai/)
[![FAISS Vector DB](https://img.shields.io/badge/RAG-FAISS%20Vector%20Store-0052CC.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, production-quality Agentic AI Radiology system built for autonomous chest radiograph analysis, multi-disease deep learning classification, explainable Grad-CAM heatmap visualization, evidence-grounded Retrieval-Augmented Generation (RAG) using FAISS, Llama 3 radiology report generation, and interactive patient communication.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Target Pathologies (8 Diseases)](#target-pathologies-8-diseases)
3. [System Architecture & 6 AI Agents](#system-architecture--6-ai-agents)
4. [Project Directory Structure](#project-directory-structure)
5. [Installation & Setup Guide](#installation--setup-guide)
6. [Training the Deep Learning Classifier](#training-the-deep-learning-classifier)
7. [Running the Application](#running-the-application)
8. [REST API Documentation](#rest-api-documentation)
9. [Database Schema](#database-schema)
10. [Automated Testing Guide](#automated-testing-guide)
11. [Production Deployment Guide](#production-deployment-guide)

---

## Project Overview

Chest radiograph interpretation requires high precision, rapid turnaround, and strict adherence to evidence-based medical literature. This system moves beyond simple deep learning classification by implementing an **Autonomous 6-Agent AI Orchestrator**:

- **Deep Learning Vision Engine**: PyTorch DenseNet121 transfer learning architecture fine-tuned for multi-label chest disease detection.
- **Visual Explainability**: Gradient-weighted Class Activation Mapping (Grad-CAM) to highlight lesion regions.
- **Image Quality Agent**: Automated signal processing for blur variance (Laplacian variance), contrast, resolution, orientation, and color photo anomaly detection.
- **RAG Knowledge Retrieval**: SentenceTransformers embeddings (`all-MiniLM-L6-v2`) and FAISS vector indexing over medical literature.
- **Llama 3 Reasoning Engine**: Zero-hallucination clinical report synthesis grounded strictly in RAG evidence.
- **Patient Assistant**: Interactive chatbot for answering patient queries in clear, non-jargon language.

---

## Target Pathologies (8 Diseases)

The system detects and provides clinical report insights for **8 primary chest diseases**:

1. **Pneumonia**: Alveolar consolidation, air bronchograms, and ground-glass opacities.
2. **Tuberculosis**: Apical/subapical cavitary lesions, tree-in-bud nodular infiltrates, and Ghon complexes.
3. **Pleural Effusion**: Fluid collection in pleural cavity, blunting of costophrenic angle, and meniscus sign.
4. **Pneumothorax**: Intrapleural air accumulation, visceral pleural line visualization, and pulmonary collapse.
5. **Cardiomegaly**: Cardiac silhouette enlargement with Cardiothoracic Ratio (CTR) > 0.50.
6. **Pulmonary Edema**: Bilateral perihilar opacity (bat-wing sign), Kerley B lines, and cephalization.
7. **Atelectasis**: Incomplete expansion or collapse of lung parenchyma and lobar volume loss.
8. **Lung Cancer**: Spiculated pulmonary nodules (>3cm), hilar enlargement, and non-resolving masses.

---

## System Architecture & 6 AI Agents

```mermaid
graph TD
    User([User / Radiologist]) -->|Upload Chest X-Ray| UploadAPI[FastAPI Upload API]
    UploadAPI --> Orchestrator[Radiology Agent Orchestrator]

    subgraph Agentic AI Ecosystem
        Orchestrator --> Agent2[Agent 2: Quality Validation Agent]
        Agent2 -->|Validate Quality & Resolution| Agent1[Agent 1: Disease Detection Agent]
        Agent1 -->|PyTorch DenseNet121 & Grad-CAM| Agent2Check[Agent 2: Confidence Evaluation]
        Agent2Check --> Agent3[Agent 3: Retrieval Agent]
        Agent3 -->|Query FAISS Vector Store| Agent4[Agent 4: Reasoning Agent]
        Agent4 -->|Synthesize Grounded Llama 3 Report| Agent5[Agent 5: Report Generation Agent]
        Agent5 -->|Assemble Report & PDF| Agent6[Agent 6: Patient Communication Agent]
    end

    Agent5 --> DB[(SQLite Database)]
    Agent5 --> PDF[PDF Report Generator]
    Agent6 -->|Interactive Q&A| UserChat[Patient Chatbot UI]
```

### Agents Breakdown
1. **Disease Detection Agent** (`detection_agent.py`): Executes PyTorch model inference, computes probabilities for all 8 target conditions, and generates Grad-CAM heatmaps.
2. **Validation Agent** (`validation_agent.py`): Checks blur ($\text{Var}(\Delta I)$), resolution ($\ge 256\times 256$), contrast, orientation, color channel variance, and prediction confidence thresholds.
3. **Retrieval Agent** (`retrieval_agent.py`): Queries FAISS vector store for top-$K$ grounded medical chunks.
4. **Reasoning Agent** (`reasoning_agent.py`): Connects to Llama 3 (via local Ollama, HuggingFace, or grounded engine) to synthesize findings, clinical summaries, and treatments.
5. **Report Generation Agent** (`report_agent.py`): Formats structured report objects and triggers ReportLab PDF rendering.
6. **Patient Communication Agent** (`communication_agent.py`): Answers follow-up patient questions using report context + RAG documents.

---

## Project Directory Structure

```
.
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI Application Entrypoint & Static Server
│   │   ├── config.py                # Central Configuration & Settings
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── routes.py            # REST API Routes (/upload, /predict, /chat, etc.)
│   │   │   └── schemas.py           # Pydantic Request/Response Models
│   │   ├── database/
│   │   │   ├── __init__.py
│   │   │   ├── connection.py        # SQLAlchemy SQLite Engine & Session Local
│   │   │   ├── models.py            # User, Prediction, Report, Chat, Document Models
│   │   │   ├── crud.py              # Database Query & Mutation Operations
│   │   │   └── init_db.py           # Database Initializer & Knowledge Seeder
│   │   ├── model/
│   │   │   ├── __init__.py
│   │   │   ├── classifier.py        # PyTorch DenseNet121 / ResNet50 Classifier
│   │   │   ├── gradcam.py           # Grad-CAM Visual Heatmap Generator
│   │   │   └── train.py            # PyTorch Model Training & Evaluation Script
│   │   ├── image_validation/
│   │   │   ├── __init__.py
│   │   │   └── validator.py         # Image Quality, Blur & Format Validator
│   │   ├── rag/
│   │   │   ├── __init__.py
│   │   │   ├── embeddings.py        # SentenceTransformers Embedding Encoder
│   │   │   ├── knowledge_base.py    # Document Chunker & Knowledge Loader
│   │   │   └── vector_store.py      # FAISS Vector Database & Top-K Retriever
│   │   ├── llm/
│   │   │   ├── __init__.py
│   │   │   └── llama_client.py      # Llama 3 Ollama / HF Client & Reasoning Engine
│   │   ├── agents/
│   │   │   ├── __init__.py
│   │   │   ├── base_agent.py        # Abstract Base Agent Class
│   │   │   ├── validation_agent.py  # Agent 2: Validation Agent
│   │   │   ├── detection_agent.py   # Agent 1: Disease Detection Agent
│   │   │   ├── retrieval_agent.py   # Agent 3: Retrieval Agent
│   │   │   ├── reasoning_agent.py   # Agent 4: Reasoning Agent
│   │   │   ├── report_agent.py      # Agent 5: Report Generation Agent
│   │   │   ├── communication_agent.py # Agent 6: Patient Communication Agent
│   │   │   └── orchestrator.py      # Master Multi-Agent Workflow Orchestrator
│   │   ├── reports/
│   │   │   ├── __init__.py
│   │   │   └── pdf_generator.py     # ReportLab Clinical PDF Generator
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── logger.py            # Structured System Logger
│   └── data/
│       ├── database.db              # SQLite Database File
│       ├── faiss_index/             # FAISS Vector Index & Metadata Storage
│       ├── weights/                 # Trained Model Checkpoints
│       ├── uploads/                 # Uploaded Images & Grad-CAM Heatmaps
│       └── generated_reports/       # Generated PDF Radiology Reports
├── frontend/
│   ├── index.html                   # Single Page Web Application
│   ├── css/
│   │   └── styles.css               # Modern Glassmorphic CSS Styling
│   └── js/
│       ├── api.js                   # REST API Client Module
│       └── app.js                   # Application State & DOM Controller
├── tests/
│   ├── test_database.py             # Database CRUD Unit Tests
│   ├── test_validation.py           # Image Quality Validator Tests
│   ├── test_model.py                # PyTorch Classifier & Grad-CAM Tests
│   ├── test_rag.py                  # FAISS RAG Retriever Tests
│   ├── test_agents.py               # Multi-Agent Workflow Tests
│   └── test_api.py                  # FastAPI REST Endpoints Tests
├── requirements.txt                 # Project Python Dependencies
└── README.md                        # Master Project Documentation
```

---

## Installation & Setup Guide

### 1. Prerequisites
- Python 3.10 or higher
- Git
- (Optional) NVIDIA GPU with CUDA support for accelerated PyTorch training
- (Optional) [Ollama](https://ollama.ai/) installed locally for running Llama 3 Instruct

### 2. Clone & Setup Virtual Environment
```bash
# Clone the repository
git clone https://github.com/your-username/agentic-ai-radiology-assistant.git
cd agentic-ai-radiology-assistant

# Create Python virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Training the Deep Learning Classifier

To train the PyTorch DenseNet121 model on the **NIH ChestX-ray14** or **RSNA Pneumonia** datasets:

```bash
# Execute PyTorch training pipeline
python -m backend.app.model.train --epochs 10 --batch_size 32 --model densenet121
```

The script will automatically:
1. Load images and multi-label disease annotations.
2. Apply data augmentations (Random Rotation, Color Jitter, Horizontal Flip).
3. Compute `BCEWithLogitsLoss` and step the `AdamW` optimizer with `CosineAnnealingLR`.
4. Save the best model checkpoint to `backend/data/weights/chest_xray_densenet121.pth`.

---

## Running the Application

### 1. Initialize & Seed Database
```bash
python -m backend.app.database.init_db
```

### 2. Launch FastAPI Server & Web Interface
```bash
python -m backend.app.main
# OR
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Access Web Application & API Docs
- **Web User Interface**: Navigate to `http://127.0.0.1:8000/` in your browser.
- **Interactive Swagger API Docs**: Navigate to `http://127.0.0.1:8000/docs`.

---

## REST API Documentation

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves Single Page Web Interface / System Status |
| `/api/v1/upload` | `POST` | Uploads X-Ray image & returns quality validation verdict |
| `/api/v1/predict` | `POST` | Executes 6-Agent workflow & returns diagnosis + report |
| `/api/v1/report/{report_id}` | `GET` | Fetches structured radiology report by ID |
| `/api/v1/chat` | `POST` | Patient Communication Agent chatbot Q&A endpoint |
| `/api/v1/chat/history/{session_id}` | `GET` | Retrieves full chat message log for session |
| `/api/v1/history` | `GET` | Retrieves scan audit trail history |
| `/api/v1/admin/stats` | `GET` | Returns real-time database metrics & disease counts |
| `/api/v1/admin/documents` | `GET` | Returns RAG medical knowledge documents list |

---

## Database Schema

```mermaid
erDiagram
    USERS ||--o{ PREDICTIONS : creates
    PREDICTIONS ||--|| REPORTS : generates
    REPORTS ||--o{ CHAT_HISTORY : references

    USERS {
        int id PK
        string username
        string email
        string role
        datetime created_at
    }

    PREDICTIONS {
        string id PK
        int user_id FK
        string patient_id
        string image_path
        string image_quality_status
        json image_quality_details
        string predicted_disease
        float confidence_score
        json all_probabilities
        string gradcam_path
        datetime created_at
    }

    REPORTS {
        string id PK
        string prediction_id FK
        string patient_id
        string predicted_disease
        float confidence_score
        text findings
        text clinical_summary
        text treatment_overview
        text precautions
        text disclaimer
        json medical_references
        string pdf_path
        datetime created_at
    }

    CHAT_HISTORY {
        int id PK
        string session_id
        string patient_id
        string report_id FK
        string sender
        text message
        json retrieved_sources
        datetime created_at
    }

    MEDICAL_DOCUMENTS {
        int id PK
        string disease_name
        string title
        string category
        text content
        string source_reference
        datetime created_at
    }
```

---

## Automated Testing Guide

Run the full automated test suite using `pytest`:

```bash
# Execute all test modules
pytest -v

# Run individual test files
pytest tests/test_validation.py -v
pytest tests/test_agents.py -v
pytest tests/test_api.py -v
```

Expected output:
```
tests/test_agents.py ..                                                  [ 11%]
tests/test_api.py .....                                                  [ 38%]
tests/test_database.py ...                                               [ 55%]
tests/test_model.py ..                                                   [ 66%]
tests/test_rag.py ...                                                    [ 83%]
tests/test_validation.py ...                                             [100%]
======================= 18 passed in 4.15s =======================
```

---

## Production Deployment Guide

### 1. Docker Deployment

Build and run using Docker:

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

Build & run container:
```bash
docker build -t radai-assistant .
docker run -d -p 8000:8000 --name radai_app radai-assistant
```

### 2. Setting Up Local Llama 3 via Ollama
To enable local hardware LLM inference:
```bash
# Install Ollama & Pull Llama 3 Instruct model
ollama pull llama3:8b-instruct-q4_0

# Set environment variable
# Windows:
$env:LLM_PROVIDER="ollama"
# Linux:
export LLM_PROVIDER="ollama"
```

### 3. Nginx Reverse Proxy Setup
```nginx
server {
    listen 80;
    server_name radai.hospital.org;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

---

## License & University Submission Notice
This project is developed as a Final Year Engineering Project. Designed for academic demonstration, medical AI research, and clinical decision support.
