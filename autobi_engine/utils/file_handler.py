"""
AutoBI Engine — File Handler Utilities
Handles file upload saving and reading into DataFrames.
"""

import os
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import UploadFile, HTTPException

from config import settings


def get_upload_dir() -> Path:
    """Return the upload directory path, creating it if needed."""
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


async def save_upload_file(file: UploadFile, upload_id: str) -> str:
    """
    Save an uploaded file to disk.
    Returns the saved file path.
    """
    # Validate file extension
    ext = file.filename.rsplit(".", 1)[-1].lower() if file.filename else ""
    if ext not in settings.SUPPORTED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Supported: {settings.SUPPORTED_FILE_TYPES}",
        )

    # Validate file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({size_mb:.1f} MB). Max: {settings.MAX_UPLOAD_SIZE_MB} MB",
        )

    # Save to disk
    upload_dir = get_upload_dir()
    safe_name = f"{upload_id}.{ext}"
    file_path = upload_dir / safe_name
    with open(file_path, "wb") as f:
        f.write(content)

    return str(file_path)


def read_file_to_dataframe(
    file_path: str,
    header_row: Optional[int] = None,
) -> pd.DataFrame:
    """
    Read a file (xlsx or csv) into a pandas DataFrame.
    If header_row is None, reads raw (no header) for header detection.
    """
    ext = file_path.rsplit(".", 1)[-1].lower()

    if ext == "csv":
        if header_row is not None:
            return pd.read_csv(file_path, header=header_row)
        return pd.read_csv(file_path, header=None)
    elif ext in ("xlsx", "xls"):
        if header_row is not None:
            return pd.read_excel(file_path, header=header_row, engine="openpyxl")
        return pd.read_excel(file_path, header=None, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def read_raw_rows(file_path: str, n_rows: int = 25) -> pd.DataFrame:
    """Read the first N rows of a file without assuming any header."""
    ext = file_path.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        return pd.read_csv(file_path, header=None, nrows=n_rows)
    elif ext in ("xlsx", "xls"):
        return pd.read_excel(file_path, header=None, nrows=n_rows, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
