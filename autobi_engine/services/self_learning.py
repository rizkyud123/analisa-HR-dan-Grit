"""
AutoBI Engine — Self-Learning v2 Service
Manages the feedback loop: stores user corrections, triggers retraining
when enough samples accumulate, and improves classification over time.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from config import settings, ML_FEATURES
from models.database import ModelFeedback, Upload, ColumnMapping
from services.database import SyncSessionLocal
from services.ml_engine import MLEngine

logger = logging.getLogger("autobi.self_learning")


class SelfLearningService:
    """
    Self-learning feedback loop (v2):
    - Stores user corrections in the model_feedback table
    - Checks if enough samples have accumulated for retraining
    - Rebuilds the ML classifier from historical feedback data
    - Scheduled to run weekly via APScheduler
    """

    def __init__(self) -> None:
        self.min_samples = settings.ML_RETRAIN_MIN_SAMPLES

    def get_feedback_count(self) -> int:
        """Return the total number of feedback records in the database."""
        with SyncSessionLocal() as session:
            count = session.execute(
                select(func.count(ModelFeedback.id))
            ).scalar_one()
            return count

    def should_retrain(self) -> bool:
        """Check if we have enough feedback samples to trigger retraining."""
        count = self.get_feedback_count()
        logger.info(f"Feedback count: {count}, min for retrain: {self.min_samples}")
        return count >= self.min_samples

    def collect_training_data(self) -> tuple:
        """
        Gather training data from the feedback table.
        For each feedback record, reconstruct the feature vector from the
        associated upload's column mappings and dataset profile.

        Returns:
            (X, y) where X is a numpy array of features and y is a list of labels.
        """
        X_list: List[List[float]] = []
        y_list: List[str] = []

        with SyncSessionLocal() as session:
            feedbacks = session.execute(
                select(ModelFeedback).order_by(ModelFeedback.timestamp)
            ).scalars().all()

            for fb in feedbacks:
                # Get the associated upload
                upload = session.execute(
                    select(Upload).where(Upload.id == fb.upload_id)
                ).scalar_one_or_none()

                if upload is None:
                    continue

                # Get column mappings for this upload
                mappings = session.execute(
                    select(ColumnMapping).where(ColumnMapping.upload_id == upload.id)
                ).scalars().all()

                # Reconstruct features from mappings
                mapped_fields = {m.mapped_field for m in mappings if m.mapped_field}

                # We store a simplified feature vector based on available data
                features = self._extract_features_from_mappings(mappings, mapped_fields)
                X_list.append(features)
                y_list.append(fb.corrected_template)

        if not X_list:
            return np.array([]), []

        return np.array(X_list, dtype=float), y_list

    def _extract_features_from_mappings(
        self,
        mappings: list,
        mapped_fields: set,
    ) -> List[float]:
        """
        Build a feature vector from column mapping records.
        This is a simplified reconstruction — in production, you'd store
        the full feature vector alongside the upload.
        """
        # Count approximate column types based on mapping
        num_numeric = 0
        num_text = 0
        num_date = 0
        unique_ratios = []
        null_ratios = []

        for m in mappings:
            field = m.mapped_field
            if field in ("revenue", "cost", "profit", "quantity"):
                num_numeric += 1
            elif field in ("date",):
                num_date += 1
            else:
                num_text += 1
            # Use similarity score as a proxy for data quality
            if m.similarity_score:
                unique_ratios.append(m.similarity_score)

        has_revenue = 1.0 if "revenue" in mapped_fields else 0.0
        has_cost = 1.0 if "cost" in mapped_fields else 0.0
        has_employee_id = 1.0 if "employee_id" in mapped_fields else 0.0
        avg_unique = float(np.mean(unique_ratios)) if unique_ratios else 0.5
        avg_null = float(np.mean(null_ratios)) if null_ratios else 0.1

        return [
            float(num_numeric),
            float(num_text),
            float(num_date),
            has_revenue,
            has_cost,
            has_employee_id,
            avg_unique,
            avg_null,
        ]

    def retrain(self) -> Dict[str, Any]:
        """
        Execute the retraining pipeline:
        1. Collect training data from feedback
        2. Train the ML model
        3. Return training summary
        """
        logger.info("Starting self-learning retrain cycle …")

        X, y = self.collect_training_data()

        if len(y) < 2:
            msg = f"Not enough training data ({len(y)} samples). Need at least 2."
            logger.warning(msg)
            return {"success": False, "message": msg}

        # Check we have at least 2 distinct classes
        if len(set(y)) < 2:
            msg = "Need at least 2 distinct template classes for training."
            logger.warning(msg)
            return {"success": False, "message": msg}

        ml_engine = MLEngine.get_instance()
        summary = ml_engine.train(X, y)

        logger.info(f"Retrain complete: {summary}")
        return {"success": True, **summary}


# ── Scheduled Job ────────────────────────────────────────────────────────

def scheduled_retrain_job() -> None:
    """
    Job function called by APScheduler on a weekly basis.
    Checks if enough feedback has accumulated and triggers retraining.
    """
    service = SelfLearningService()
    if service.should_retrain():
        result = service.retrain()
        logger.info(f"Scheduled retrain result: {result}")
    else:
        logger.info("Scheduled retrain skipped: not enough feedback samples.")
