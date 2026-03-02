"""
AutoBI Engine — ML Training Pipeline
Standalone script to train the template classifier from:
  1. Synthetic training data (bootstrap)
  2. Historical feedback data from the database

Usage:
    python -m ml_pipeline.train --mode synthetic
    python -m ml_pipeline.train --mode feedback
    python -m ml_pipeline.train --mode both
"""

import argparse
import logging
import sys
import os

import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ML_FEATURES
from services.ml_engine import MLEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("autobi.train")


def generate_synthetic_data(n_samples: int = 500) -> tuple:
    """
    Generate synthetic training data for bootstrapping the classifier.
    Creates feature vectors that mimic real dataset profiles for each template.

    Returns:
        (X, y) — numpy array of features and list of template labels.
    """
    rng = np.random.RandomState(42)
    X_list = []
    y_list = []

    for _ in range(n_samples):
        template = rng.choice(["sales", "finance", "hr"])

        if template == "sales":
            features = [
                rng.randint(3, 8),      # num_numeric_columns (sales has many numeric)
                rng.randint(2, 5),      # num_text_columns
                rng.randint(1, 3),      # num_date_columns
                1.0,                     # has_revenue (always for sales)
                rng.choice([0.0, 1.0], p=[0.6, 0.4]),  # has_cost (sometimes)
                0.0,                     # has_employee_id (rarely)
                rng.uniform(0.3, 0.8),  # avg_unique_ratio
                rng.uniform(0.0, 0.15), # avg_null_ratio
            ]
        elif template == "finance":
            features = [
                rng.randint(4, 10),     # num_numeric_columns (finance has many)
                rng.randint(1, 4),      # num_text_columns
                rng.randint(1, 3),      # num_date_columns
                rng.choice([0.0, 1.0], p=[0.3, 0.7]),  # has_revenue
                1.0,                     # has_cost (always for finance)
                0.0,                     # has_employee_id
                rng.uniform(0.2, 0.7),  # avg_unique_ratio
                rng.uniform(0.0, 0.1),  # avg_null_ratio
            ]
        else:  # hr
            features = [
                rng.randint(1, 5),      # num_numeric_columns
                rng.randint(3, 8),      # num_text_columns (HR has many text fields)
                rng.randint(0, 2),      # num_date_columns
                0.0,                     # has_revenue
                0.0,                     # has_cost
                1.0,                     # has_employee_id (always for HR)
                rng.uniform(0.4, 0.9),  # avg_unique_ratio
                rng.uniform(0.0, 0.2),  # avg_null_ratio
            ]

        # Add some noise to make it realistic
        features = [
            f + rng.normal(0, 0.05) if isinstance(f, float) else f
            for f in features
        ]

        X_list.append(features)
        y_list.append(template)

    return np.array(X_list, dtype=float), y_list


def train_from_feedback() -> tuple:
    """
    Collect training data from the database feedback table.
    Returns (X, y) or raises if not enough data.
    """
    from services.self_learning import SelfLearningService

    service = SelfLearningService()
    X, y = service.collect_training_data()

    if len(y) < 2:
        raise ValueError(f"Not enough feedback data: {len(y)} samples (need >= 2).")

    return X, y


def main():
    parser = argparse.ArgumentParser(description="AutoBI ML Training Pipeline")
    parser.add_argument(
        "--mode",
        choices=["synthetic", "feedback", "both"],
        default="synthetic",
        help="Training data source: synthetic (bootstrap), feedback (DB), or both.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Number of synthetic samples to generate (only for synthetic/both modes).",
    )
    args = parser.parse_args()

    logger.info(f"Training mode: {args.mode}")

    X_parts = []
    y_parts = []

    # Synthetic data
    if args.mode in ("synthetic", "both"):
        logger.info(f"Generating {args.samples} synthetic training samples …")
        X_syn, y_syn = generate_synthetic_data(args.samples)
        X_parts.append(X_syn)
        y_parts.extend(y_syn)
        logger.info(f"  Synthetic: {len(y_syn)} samples")

    # Feedback data
    if args.mode in ("feedback", "both"):
        try:
            logger.info("Collecting feedback data from database …")
            X_fb, y_fb = train_from_feedback()
            X_parts.append(X_fb)
            y_parts.extend(y_fb)
            logger.info(f"  Feedback: {len(y_fb)} samples")
        except Exception as e:
            logger.warning(f"Feedback data collection failed: {e}")
            if args.mode == "feedback":
                logger.error("No data available for training. Exiting.")
                sys.exit(1)

    # Combine
    X = np.vstack(X_parts)
    y = y_parts

    logger.info(f"Total training samples: {len(y)}")
    logger.info(f"Label distribution: { {l: y.count(l) for l in set(y)} }")

    # Train
    ml_engine = MLEngine.get_instance()
    summary = ml_engine.train(X, y)

    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info(f"  Samples:  {summary['samples']}")
    logger.info(f"  Labels:   {summary['labels']}")
    logger.info(f"  Accuracy: {summary['train_accuracy']}")
    logger.info(f"  Model:    {summary['model_path']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
