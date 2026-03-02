"""
AutoBI Engine — Feedback Router
Accepts user corrections for the self-learning feedback loop.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Upload, ModelFeedback, User
from models.schemas import FeedbackRequest, FeedbackResponse
from services.database import get_db
from utils.auth import get_current_user

logger = logging.getLogger("autobi.feedback")
router = APIRouter()


@router.post("/feedback/{upload_id}", response_model=FeedbackResponse, status_code=201)
async def submit_feedback(
    upload_id: uuid.UUID,
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Submit a correction for a processed upload.
    This feeds into the self-learning loop to improve future classifications.

    The user can correct:
    - The detected template (e.g., "sales" → "finance")
    - Individual column mappings (optional)
    """
    # Verify the upload exists and belongs to the user
    result = await db.execute(
        select(Upload).where(Upload.id == upload_id, Upload.user_id == current_user.id)
    )
    upload = result.scalar_one_or_none()

    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found.")

    if upload.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Upload is not in 'completed' state (current: {upload.status}).",
        )

    # Create feedback record
    feedback = ModelFeedback(
        upload_id=upload.id,
        corrected_template=payload.corrected_template,
        corrected_mappings=payload.corrected_mappings,
    )
    db.add(feedback)
    await db.flush()
    await db.refresh(feedback)

    logger.info(
        f"Feedback received for upload {upload_id}: "
        f"template={payload.corrected_template}"
    )

    return FeedbackResponse(
        id=feedback.id,
        upload_id=feedback.upload_id,
        corrected_template=feedback.corrected_template,
        timestamp=feedback.timestamp,
    )


@router.post("/retrain", tags=["Self-Learning"])
async def trigger_retrain(
    current_user: User = Depends(get_current_user),
):
    """
    Manually trigger the self-learning retrain cycle.
    Collects all feedback data and retrains the ML classifier.
    """
    from services.self_learning import SelfLearningService

    service = SelfLearningService()
    feedback_count = service.get_feedback_count()

    if feedback_count < 2:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough feedback for retraining ({feedback_count} samples). Need at least 2.",
        )

    result = service.retrain()

    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("message", "Retrain failed."))

    return {
        "status": "retrained",
        "details": result,
    }
