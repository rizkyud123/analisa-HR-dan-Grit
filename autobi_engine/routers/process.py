"""
AutoBI Engine — Process Router
Triggers the full processing pipeline on an uploaded file.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Upload, ColumnMapping, ValidationReport, User
from models.schemas import ProcessingResponse
from services.database import get_db
from services.processing import ProcessingOrchestrator
from utils.auth import get_current_user

logger = logging.getLogger("autobi.process")
router = APIRouter()


@router.post("/process/{upload_id}", response_model=ProcessingResponse)
async def process_upload(
    upload_id: uuid.UUID,
    push_to_powerbi: bool = Query(False, description="Push results to Power BI"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Run the full AutoBI processing pipeline on an uploaded file.

    Pipeline steps:
    1. Header Detection
    2. Semantic Column Mapping
    3. Pattern Analysis
    4. Column Clustering
    5. ML Template Classification
    6. Validation
    7. KPI Computation
    8. (Optional) Power BI Push
    """
    # Fetch the upload record
    result = await db.execute(
        select(Upload).where(Upload.id == upload_id, Upload.user_id == current_user.id)
    )
    upload = result.scalar_one_or_none()

    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found.")

    if not upload.file_path:
        raise HTTPException(status_code=400, detail="Upload has no associated file.")

    # Mark as processing
    upload.status = "processing"
    await db.flush()

    try:
        # Run the pipeline
        orchestrator = ProcessingOrchestrator()
        pipeline_result = await orchestrator.run_pipeline(
            file_path=upload.file_path,
            push_to_powerbi=push_to_powerbi,
            dataset_name=f"AutoBI_{upload.file_name}",
        )

        # ── Persist results to database ──────────────────────────────────

        # Update upload record
        classification = pipeline_result["classification"]
        upload.detected_template = classification["template"]
        upload.confidence_score = classification["confidence"]
        upload.status = "completed"
        upload.kpi_results = pipeline_result["kpi_results"]
        upload.dashboard_url = pipeline_result.get("dashboard_url")

        # Save column mappings
        for m in pipeline_result["column_mappings"]:
            mapping = ColumnMapping(
                upload_id=upload.id,
                original_column=m["original_column"],
                mapped_field=m.get("mapped_field"),
                similarity_score=m.get("similarity_score"),
                mapping_method=m.get("mapping_method"),
            )
            db.add(mapping)

        # Save validation report
        validation = pipeline_result["validation"]
        report = ValidationReport(
            upload_id=upload.id,
            error_count=validation["error_count"],
            warning_count=validation["warning_count"],
            report_json={
                "errors": validation["errors"],
                "warnings": validation["warnings"],
            },
        )
        db.add(report)

        await db.flush()

        # ── Build response ───────────────────────────────────────────────
        header = pipeline_result["header_detection"]
        clustering = pipeline_result["clustering"]

        return ProcessingResponse(
            upload_id=upload.id,
            status="completed",
            header_detection={
                "detected_header_row": header["detected_header_row"],
                "confidence": header["confidence"],
                "headers": header["headers"],
            },
            column_mappings=pipeline_result["column_mappings"],
            pattern_analysis=pipeline_result["pattern_analysis"],
            clustering={
                "n_clusters": clustering["n_clusters"],
                "cluster_labels": clustering["cluster_labels"],
                "cluster_summary": {
                    str(k): v for k, v in clustering["cluster_summary"].items()
                },
            },
            classification={
                "template": classification["template"],
                "confidence": classification["confidence"],
                "method": classification["method"],
            },
            validation={
                "upload_id": upload.id,
                "error_count": validation["error_count"],
                "warning_count": validation["warning_count"],
                "errors": validation["errors"],
                "warnings": validation["warnings"],
            },
            kpi_results=pipeline_result["kpi_results"],
            dashboard_url=pipeline_result.get("dashboard_url"),
        )

    except Exception as e:
        upload.status = "failed"
        await db.flush()
        logger.error(f"Processing failed for upload {upload_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")
