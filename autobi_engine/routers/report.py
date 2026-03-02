"""
AutoBI Engine — Report Router
Retrieves processing results and reports for a given upload.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Upload, ColumnMapping, ValidationReport, User
from models.schemas import (
    ReportResponse,
    ColumnMappingItem,
    ValidationReportResponse,
    KPIResultItem,
)
from services.database import get_db
from utils.auth import get_current_user

logger = logging.getLogger("autobi.report")
router = APIRouter()


@router.get("/report/{upload_id}", response_model=ReportResponse)
async def get_report(
    upload_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Retrieve the full processing report for an upload.
    Includes column mappings, validation results, KPI results, and dashboard URL.
    """
    # Fetch upload
    result = await db.execute(
        select(Upload).where(Upload.id == upload_id, Upload.user_id == current_user.id)
    )
    upload = result.scalar_one_or_none()

    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found.")

    # Fetch column mappings
    mappings_result = await db.execute(
        select(ColumnMapping).where(ColumnMapping.upload_id == upload_id)
    )
    mappings = mappings_result.scalars().all()

    mapping_items = [
        ColumnMappingItem(
            original_column=m.original_column,
            mapped_field=m.mapped_field,
            similarity_score=m.similarity_score,
            mapping_method=m.mapping_method,
        )
        for m in mappings
    ]

    # Fetch validation report
    val_result = await db.execute(
        select(ValidationReport)
        .where(ValidationReport.upload_id == upload_id)
        .order_by(ValidationReport.created_at.desc())
        .limit(1)
    )
    val_report = val_result.scalar_one_or_none()

    validation_response = None
    if val_report:
        report_json = val_report.report_json or {}
        validation_response = ValidationReportResponse(
            upload_id=upload_id,
            error_count=val_report.error_count,
            warning_count=val_report.warning_count,
            errors=report_json.get("errors", []),
            warnings=report_json.get("warnings", []),
        )

    # Parse KPI results from upload record
    kpi_items = None
    if upload.kpi_results:
        kpi_items = [
            KPIResultItem(
                name=k["name"],
                formula=k["formula"],
                value=k.get("value"),
                error=k.get("error"),
            )
            for k in upload.kpi_results
        ]

    return ReportResponse(
        upload_id=upload.id,
        file_name=upload.file_name,
        detected_template=upload.detected_template,
        confidence_score=upload.confidence_score,
        status=upload.status,
        column_mappings=mapping_items,
        validation=validation_response,
        kpi_results=kpi_items,
        dashboard_url=upload.dashboard_url,
    )
