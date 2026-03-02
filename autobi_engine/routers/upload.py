"""
AutoBI Engine — Upload Router
Handles file upload endpoint.
"""

import logging

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Upload, User
from models.schemas import UploadResponse
from services.database import get_db
from utils.auth import get_current_user
from utils.file_handler import save_upload_file

logger = logging.getLogger("autobi.upload")
router = APIRouter()


@router.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_file(
    file: UploadFile = File(..., description="Excel (.xlsx) or CSV (.csv) file"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload a data file for processing.
    Saves the file to disk and creates an upload record in the database.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    # Create upload record first to get the ID
    upload = Upload(
        user_id=current_user.id,
        file_name=file.filename,
        status="uploaded",
    )
    db.add(upload)
    await db.flush()
    await db.refresh(upload)

    # Save file to disk using the upload ID as filename
    try:
        file_path = await save_upload_file(file, str(upload.id))
        upload.file_path = file_path
        await db.flush()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File save failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    logger.info(f"File uploaded: {file.filename} -> {upload.id}")
    return upload
