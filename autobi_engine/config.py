"""
AutoBI Engine — Central Configuration
Loads all settings from environment variables with sensible defaults.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List, Dict, Any
import json


class Settings(BaseSettings):
    """Application-wide settings loaded from .env or environment."""

    # ── App ──────────────────────────────────────────────────────────────
    APP_ENV: str = "production"
    APP_SECRET_KEY: str = "change-me-to-a-random-secret-key"
    APP_DEBUG: bool = False
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    # ── Database ─────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://autobi:securepassword@db:5432/autobi_db"
    DATABASE_URL_SYNC: str = "postgresql://autobi:securepassword@db:5432/autobi_db"

    # ── Upload ───────────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIR: str = "uploads"
    SUPPORTED_FILE_TYPES: List[str] = ["xlsx", "csv"]

    # ── AI Engine ────────────────────────────────────────────────────────
    SEMANTIC_MODEL: str = "all-MiniLM-L6-v2"
    SEMANTIC_THRESHOLD: float = 0.75
    CLUSTERING_METHOD: str = "KMeans"
    CLUSTERING_DEFAULT_K: int = 6

    # ── Header Detection ─────────────────────────────────────────────────
    HEADER_SCAN_LIMIT_ROWS: int = 25
    HEADER_WEIGHT_TEXT_OVER_NUMERIC: int = 2
    HEADER_WEIGHT_KEYWORD_MATCH: int = 3
    HEADER_WEIGHT_SHORT_TEXT_BONUS: int = 1

    # ── ML Engine ────────────────────────────────────────────────────────
    ML_MODEL_PATH: str = "models_store/template_classifier.pkl"
    ML_CLASSIFICATION_THRESHOLD: float = 0.60
    ML_N_ESTIMATORS: int = 100
    ML_MAX_DEPTH: int = 12
    ML_RETRAIN_MIN_SAMPLES: int = 100

    # ── Power BI ─────────────────────────────────────────────────────────
    POWERBI_API_BASE: str = "https://api.powerbi.com/v1.0/myorg"
    POWERBI_CLIENT_ID: str = ""
    POWERBI_CLIENT_SECRET: str = ""
    POWERBI_TENANT_ID: str = ""
    POWERBI_WORKSPACE_ID: str = ""

    # ── JWT Auth ─────────────────────────────────────────────────────────
    JWT_SECRET_KEY: str = "change-me-jwt-secret"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_MINUTES: int = 60

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton instance
settings = Settings()


# ── Static Configuration (from master JSON) ─────────────────────────────

MAPPING_DICTIONARY: Dict[str, List[str]] = {
    "date": ["date", "order_date", "transaction_date", "invoice_date", "tanggal"],
    "revenue": ["revenue", "sales", "amount", "income", "omzet"],
    "cost": ["cost", "expense", "cogs", "biaya"],
    "profit": ["profit", "net_profit"],
    "quantity": ["qty", "quantity", "units"],
    "customer_name": ["customer", "client", "buyer"],
    "product_name": ["product", "item", "sku"],
    "employee_id": ["employee_id", "emp_id", "staff_id"],
}

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "sales": {
        "core_fields": ["date", "revenue"],
        "optional_fields": ["customer_name", "product_name", "quantity"],
    },
    "finance": {
        "core_fields": ["date"],
        "optional_fields": ["cost", "profit"],
    },
    "hr": {
        "core_fields": ["employee_id"],
        "optional_fields": [],
    },
}

KPI_LIBRARY: Dict[str, list] = {
    "sales": [
        {"name": "Total Revenue", "formula": "SUM(revenue)"},
        {"name": "Revenue Growth %", "formula": "(Current-Previous)/Previous"},
    ],
    "finance": [
        {"name": "Gross Profit", "formula": "SUM(revenue)-SUM(cost)"},
    ],
    "hr": [
        {"name": "Headcount", "formula": "COUNT(employee_id)"},
    ],
}

VALIDATION_RULES: Dict[str, Dict[str, Any]] = {
    "sales": {
        "mandatory": ["date", "revenue"],
        "non_negative": ["revenue"],
    },
}

PATTERN_METRICS: List[str] = [
    "dtype", "null_ratio", "unique_ratio", "negative_ratio",
    "mean", "std", "min", "max",
]

ML_FEATURES: List[str] = [
    "num_numeric_columns", "num_text_columns", "num_date_columns",
    "has_revenue", "has_cost", "has_employee_id",
    "avg_unique_ratio", "avg_null_ratio",
]

WORKFLOW_PIPELINE: List[str] = [
    "Upload File",
    "Header Detection",
    "Semantic Mapping",
    "Column Clustering",
    "Pattern Analysis",
    "ML Classification",
    "Validation",
    "KPI Attachment",
    "Store Results in DB",
    "Push to Power BI",
    "Trigger Refresh",
    "Return Dashboard URL",
    "Collect User Feedback",
    "Self-Learning Retrain",
]
