"""
AutoBI Engine — FastAPI Application Entry Point
Version 2.0.0 | Production-grade AutoBI processing platform.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from services.database import init_db
from routers import upload, process, report, feedback, auth

# ── Logging ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.DEBUG if settings.APP_DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("autobi")


# ── Lifespan (startup / shutdown) ────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize DB tables and load ML model. Shutdown: cleanup."""
    logger.info("AutoBI Engine starting up …")
    await init_db()
    logger.info("Database tables ensured.")

    # Pre-load the sentence-transformer model in background (lazy on first use)
    try:
        from services.ai_engine import AIEngine
        AIEngine.get_instance()
        logger.info("AI Engine singleton initialized.")
    except Exception as e:
        logger.warning(f"AI Engine pre-load skipped: {e}")

    yield

    logger.info("AutoBI Engine shutting down …")


# ── FastAPI App ──────────────────────────────────────────────────────────

app = FastAPI(
    title="AutoBI Engine",
    description=(
        "Production-grade AutoBI platform with AI semantic mapping, "
        "ML template classification, validation, KPI computation, "
        "and Power BI integration."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ──────────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/auth", tags=["Authentication"])
app.include_router(upload.router, prefix="", tags=["Upload"])
app.include_router(process.router, prefix="", tags=["Processing"])
app.include_router(report.router, prefix="", tags=["Reports"])
app.include_router(feedback.router, prefix="", tags=["Feedback"])


# ── Health Check ─────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "environment": settings.APP_ENV,
    }


@app.get("/", tags=["System"])
async def root():
    return {
        "name": "AutoBI Engine",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
    }
