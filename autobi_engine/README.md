# AutoBI Engine v2.0.0

> Production-grade AutoBI platform with AI semantic mapping, ML template classification, validation, KPI computation, Power BI integration, and self-learning feedback loop.

---

## Architecture

```
autobi_engine/
├── main.py                      # FastAPI app entry point
├── config.py                    # Central configuration (env + static)
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Production Docker image
├── docker-compose.yml           # API + PostgreSQL stack
├── alembic.ini                  # Database migration config
├── .env.example                 # Environment variable template
│
├── models/
│   ├── database.py              # SQLAlchemy ORM models
│   └── schemas.py               # Pydantic request/response schemas
│
├── routers/
│   ├── auth.py                  # POST /auth/register, POST /auth/login
│   ├── upload.py                # POST /upload
│   ├── process.py               # POST /process/{upload_id}
│   ├── report.py                # GET  /report/{upload_id}
│   └── feedback.py              # POST /feedback/{upload_id}, POST /retrain
│
├── services/
│   ├── database.py              # Async/sync SQLAlchemy engine & sessions
│   ├── ai_engine.py             # Semantic mapping, header detection, clustering, patterns
│   ├── ml_engine.py             # RandomForest classifier with rule-based fallback
│   ├── validation_engine.py     # Template-specific data validation
│   ├── kpi_engine.py            # Dynamic KPI formula execution
│   ├── powerbi.py               # Power BI REST API integration
│   ├── processing.py            # Full pipeline orchestrator
│   └── self_learning.py         # Feedback loop & retrain logic
│
├── utils/
│   ├── auth.py                  # JWT + bcrypt password utilities
│   └── file_handler.py          # File upload/read utilities
│
├── ml_pipeline/
│   ├── train.py                 # Standalone training script
│   └── scheduler.py             # APScheduler weekly retrain job
│
├── uploads/                     # Uploaded files (gitignored)
└── models_store/                # Trained ML models (gitignored)
```

---

## Processing Pipeline

```
Upload File
    → Header Detection (scan first N rows, score for header likelihood)
    → Semantic Mapping (sentence-transformers cosine similarity + dictionary fallback)
    → Column Clustering (KMeans on statistical profiles)
    → Pattern Analysis (dtype, null_ratio, unique_ratio, negative_ratio, stats)
    → ML Classification (RandomForest → template: sales/finance/hr)
    → Validation (mandatory fields, non-negative checks, data quality)
    → KPI Computation (SUM, COUNT, AVG, arithmetic formulas)
    → Store Results in PostgreSQL
    → Push to Power BI (optional)
    → Return Dashboard URL
    → Collect User Feedback
    → Self-Learning Retrain (weekly)
```

---

## API Endpoints

| Method | Endpoint                  | Description                          | Auth |
|--------|---------------------------|--------------------------------------|------|
| POST   | `/auth/register`          | Register a new user                  | No   |
| POST   | `/auth/login`             | Login and get JWT token              | No   |
| POST   | `/upload`                 | Upload an Excel/CSV file             | Yes  |
| POST   | `/process/{upload_id}`    | Run full processing pipeline         | Yes  |
| GET    | `/report/{upload_id}`     | Get processing results               | Yes  |
| POST   | `/feedback/{upload_id}`   | Submit template/mapping correction   | Yes  |
| POST   | `/retrain`                | Manually trigger ML retrain          | Yes  |
| GET    | `/health`                 | Health check                         | No   |
| GET    | `/docs`                   | Swagger UI (auto-generated)          | No   |

---

## Quick Start (Local Development)

### Prerequisites
- Python 3.11+
- PostgreSQL 15+
- Docker & Docker Compose (optional)

### Option 1: Docker Compose (Recommended)

```bash
# Clone and enter the project
cd autobi_engine

# Copy environment file
cp .env.example .env
# Edit .env with your settings

# Start everything
docker-compose up --build -d

# The API is now running at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### Option 2: Local Python

```bash
cd autobi_engine

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
# Edit .env — set DATABASE_URL to your local PostgreSQL

# Bootstrap the ML model (synthetic data)
python -m ml_pipeline.train --mode synthetic --samples 500

# Start the API server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Example API Usage

### 1. Register a User

```bash
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "securepass123"}'
```

**Response:**
```json
{
  "id": "a1b2c3d4-...",
  "email": "user@example.com",
  "created_at": "2026-03-02T10:00:00Z"
}
```

### 2. Login

```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "securepass123"}'
```

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

### 3. Upload a File

```bash
curl -X POST http://localhost:8000/upload \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..." \
  -F "file=@sales_data.xlsx"
```

**Response:**
```json
{
  "id": "f5e6d7c8-...",
  "file_name": "sales_data.xlsx",
  "upload_time": "2026-03-02T10:01:00Z",
  "status": "uploaded"
}
```

### 4. Process the Upload

```bash
curl -X POST "http://localhost:8000/process/f5e6d7c8-...?push_to_powerbi=false" \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..."
```

**Response:**
```json
{
  "upload_id": "f5e6d7c8-...",
  "status": "completed",
  "header_detection": {
    "detected_header_row": 0,
    "confidence": 0.85,
    "headers": ["Date", "Customer", "Product", "Revenue", "Quantity"]
  },
  "column_mappings": [
    {"original_column": "Date", "mapped_field": "date", "similarity_score": 1.0, "mapping_method": "dictionary"},
    {"original_column": "Revenue", "mapped_field": "revenue", "similarity_score": 1.0, "mapping_method": "dictionary"},
    {"original_column": "Customer", "mapped_field": "customer_name", "similarity_score": 0.92, "mapping_method": "semantic"}
  ],
  "classification": {
    "template": "sales",
    "confidence": 0.94,
    "method": "ml"
  },
  "validation": {
    "error_count": 0,
    "warning_count": 1,
    "errors": [],
    "warnings": [{"field": "__all__", "warning_type": "duplicate_rows", "message": "Dataset contains 3 duplicate rows."}]
  },
  "kpi_results": [
    {"name": "Total Revenue", "formula": "SUM(revenue)", "value": 1250000.0, "error": null}
  ]
}
```

### 5. Submit Feedback

```bash
curl -X POST http://localhost:8000/feedback/f5e6d7c8-... \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..." \
  -H "Content-Type: application/json" \
  -d '{"corrected_template": "sales", "corrected_mappings": {"Customer": "customer_name"}}'
```

### 6. Trigger Retrain

```bash
curl -X POST http://localhost:8000/retrain \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..."
```

---

## ML Training Pipeline

### Bootstrap with Synthetic Data

```bash
python -m ml_pipeline.train --mode synthetic --samples 500
```

### Train from Database Feedback

```bash
python -m ml_pipeline.train --mode feedback
```

### Combined Training

```bash
python -m ml_pipeline.train --mode both --samples 300
```

### Scheduled Weekly Retrain

```bash
# Run as a separate process
python -m ml_pipeline.scheduler
# Triggers every Sunday at 02:00 UTC
```

---

## Database Schema

| Table               | Key Columns                                                    |
|---------------------|----------------------------------------------------------------|
| `users`             | id (UUID), email, password_hash, created_at                    |
| `uploads`           | id, user_id, file_name, detected_template, confidence_score    |
| `column_mappings`   | id, upload_id, original_column, mapped_field, similarity_score |
| `validation_reports`| id, upload_id, error_count, warning_count, report_json (JSONB) |
| `model_feedback`    | id, upload_id, corrected_template, corrected_mappings, timestamp|

---

## Cloud Deployment

### Render

1. Create a new **Web Service** from your Git repo
2. Set **Build Command**: `pip install -r requirements.txt`
3. Set **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Add a **PostgreSQL** database from Render dashboard
5. Set environment variables from `.env.example`
6. Deploy

### AWS (ECS + RDS)

```bash
# Build and push Docker image
docker build -t autobi-engine .
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag autobi-engine:latest <account>.dkr.ecr.<region>.amazonaws.com/autobi-engine:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/autobi-engine:latest

# Create ECS service with the image
# Create RDS PostgreSQL instance
# Set DATABASE_URL in ECS task definition environment
```

### GCP (Cloud Run + Cloud SQL)

```bash
# Build with Cloud Build
gcloud builds submit --tag gcr.io/<project>/autobi-engine

# Deploy to Cloud Run
gcloud run deploy autobi-engine \
  --image gcr.io/<project>/autobi-engine \
  --platform managed \
  --port 8000 \
  --set-env-vars DATABASE_URL=postgresql+asyncpg://... \
  --allow-unauthenticated

# Create Cloud SQL PostgreSQL instance and connect via VPC
```

---

## Configuration Reference

All settings are loaded from environment variables (see `.env.example`):

| Variable                  | Default                          | Description                    |
|---------------------------|----------------------------------|--------------------------------|
| `DATABASE_URL`            | `postgresql+asyncpg://...`       | Async database connection      |
| `DATABASE_URL_SYNC`       | `postgresql://...`               | Sync connection (ML training)  |
| `SEMANTIC_MODEL`          | `all-MiniLM-L6-v2`              | Sentence-transformer model     |
| `SEMANTIC_THRESHOLD`      | `0.75`                           | Min cosine similarity          |
| `ML_MODEL_PATH`           | `models_store/template_classifier.pkl` | Trained model path      |
| `ML_CLASSIFICATION_THRESHOLD` | `0.60`                       | Min ML confidence              |
| `ML_RETRAIN_MIN_SAMPLES`  | `100`                            | Feedback samples before retrain|
| `JWT_SECRET_KEY`          | (change me)                      | JWT signing secret             |
| `POWERBI_CLIENT_ID`       | (empty)                          | Power BI OAuth client ID       |

---

## License

MIT
