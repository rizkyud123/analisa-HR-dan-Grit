"""
AutoBI Engine — SQLAlchemy Database Models
Defines all ORM models matching the database_schema from the master config.
"""

import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Integer, Text, DateTime, ForeignKey, JSON, Boolean,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, JSONB
from sqlalchemy.orm import relationship, DeclarativeBase
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


class User(Base):
    """Registered users of the AutoBI platform."""
    __tablename__ = "users"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    uploads = relationship("Upload", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User {self.email}>"


class Upload(Base):
    """Tracks each file upload and its processing results."""
    __tablename__ = "uploads"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    file_name = Column(String(512), nullable=False)
    file_path = Column(String(1024), nullable=True)
    upload_time = Column(DateTime(timezone=True), server_default=func.now())
    detected_template = Column(String(100), nullable=True)
    confidence_score = Column(Float, nullable=True)
    status = Column(String(50), default="uploaded")  # uploaded | processing | completed | failed
    kpi_results = Column(JSONB, nullable=True)
    dashboard_url = Column(String(1024), nullable=True)

    # Relationships
    user = relationship("User", back_populates="uploads")
    column_mappings = relationship("ColumnMapping", back_populates="upload", cascade="all, delete-orphan")
    validation_reports = relationship("ValidationReport", back_populates="upload", cascade="all, delete-orphan")
    feedback = relationship("ModelFeedback", back_populates="upload", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Upload {self.file_name} [{self.status}]>"


class ColumnMapping(Base):
    """Stores the AI-generated column-to-field mappings for each upload."""
    __tablename__ = "column_mappings"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    upload_id = Column(PG_UUID(as_uuid=True), ForeignKey("uploads.id"), nullable=False)
    original_column = Column(String(255), nullable=False)
    mapped_field = Column(String(255), nullable=True)
    similarity_score = Column(Float, nullable=True)
    mapping_method = Column(String(50), nullable=True)  # semantic | dictionary | manual

    # Relationships
    upload = relationship("Upload", back_populates="column_mappings")

    def __repr__(self) -> str:
        return f"<ColumnMapping {self.original_column} -> {self.mapped_field}>"


class ValidationReport(Base):
    """Stores validation results for each processed upload."""
    __tablename__ = "validation_reports"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    upload_id = Column(PG_UUID(as_uuid=True), ForeignKey("uploads.id"), nullable=False)
    error_count = Column(Integer, default=0)
    warning_count = Column(Integer, default=0)
    report_json = Column(JSONB, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    upload = relationship("Upload", back_populates="validation_reports")

    def __repr__(self) -> str:
        return f"<ValidationReport errors={self.error_count} warnings={self.warning_count}>"


class ModelFeedback(Base):
    """Stores user corrections for the self-learning feedback loop."""
    __tablename__ = "model_feedback"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    upload_id = Column(PG_UUID(as_uuid=True), ForeignKey("uploads.id"), nullable=False)
    corrected_template = Column(String(100), nullable=False)
    corrected_mappings = Column(JSONB, nullable=True)  # Optional column mapping corrections
    timestamp = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    upload = relationship("Upload", back_populates="feedback")

    def __repr__(self) -> str:
        return f"<ModelFeedback upload={self.upload_id} template={self.corrected_template}>"
