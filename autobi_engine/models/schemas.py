"""
AutoBI Engine — Pydantic Schemas
Request/response models for all API endpoints.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, EmailStr, Field


# ── Auth Schemas ─────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: str = Field(..., description="User email address")
    password: str = Field(..., min_length=8, description="Password (min 8 chars)")


class UserResponse(BaseModel):
    id: uuid.UUID
    email: str
    created_at: datetime

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ── Upload Schemas ───────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    id: uuid.UUID
    file_name: str
    upload_time: datetime
    status: str

    class Config:
        from_attributes = True


# ── Column Mapping Schemas ───────────────────────────────────────────────

class ColumnMappingItem(BaseModel):
    original_column: str
    mapped_field: Optional[str] = None
    similarity_score: Optional[float] = None
    mapping_method: Optional[str] = None


class ColumnMappingResponse(BaseModel):
    upload_id: uuid.UUID
    mappings: List[ColumnMappingItem]


# ── Processing Schemas ───────────────────────────────────────────────────

class HeaderDetectionResult(BaseModel):
    detected_header_row: int
    confidence: float
    headers: List[str]


class PatternAnalysisItem(BaseModel):
    column: str
    dtype: str
    null_ratio: float
    unique_ratio: float
    negative_ratio: float
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None


class ClusteringResult(BaseModel):
    n_clusters: int
    cluster_labels: Dict[str, int]
    cluster_summary: Dict[int, List[str]]


class ClassificationResult(BaseModel):
    template: str
    confidence: float
    method: str  # ml | rule_based


class ValidationError(BaseModel):
    field: str
    error_type: str
    message: str
    row_indices: Optional[List[int]] = None


class ValidationWarning(BaseModel):
    field: str
    warning_type: str
    message: str


class ValidationReportResponse(BaseModel):
    upload_id: uuid.UUID
    error_count: int
    warning_count: int
    errors: List[ValidationError]
    warnings: List[ValidationWarning]


class KPIResultItem(BaseModel):
    name: str
    formula: str
    value: Optional[float] = None
    error: Optional[str] = None


class ProcessingResponse(BaseModel):
    upload_id: uuid.UUID
    status: str
    header_detection: HeaderDetectionResult
    column_mappings: List[ColumnMappingItem]
    pattern_analysis: List[PatternAnalysisItem]
    clustering: ClusteringResult
    classification: ClassificationResult
    validation: ValidationReportResponse
    kpi_results: List[KPIResultItem]
    dashboard_url: Optional[str] = None


# ── Report Schemas ───────────────────────────────────────────────────────

class ReportResponse(BaseModel):
    upload_id: uuid.UUID
    file_name: str
    detected_template: Optional[str]
    confidence_score: Optional[float]
    status: str
    column_mappings: List[ColumnMappingItem]
    validation: Optional[ValidationReportResponse] = None
    kpi_results: Optional[List[KPIResultItem]] = None
    dashboard_url: Optional[str] = None

    class Config:
        from_attributes = True


# ── Feedback Schemas ─────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    corrected_template: str = Field(..., description="The correct template label")
    corrected_mappings: Optional[Dict[str, str]] = Field(
        None, description="Optional dict of {original_column: correct_mapped_field}"
    )


class FeedbackResponse(BaseModel):
    id: uuid.UUID
    upload_id: uuid.UUID
    corrected_template: str
    timestamp: datetime

    class Config:
        from_attributes = True


# ── Health Check ─────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
