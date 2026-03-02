"""
AutoBI Engine — ML Engine Service
RandomForest template classifier with rule-based fallback.
Supports model persistence via joblib and retraining from feedback.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import settings, TEMPLATES, ML_FEATURES

logger = logging.getLogger("autobi.ml_engine")


class MLEngine:
    """
    Template classifier that predicts which template (sales, finance, hr)
    best matches a given dataset based on extracted features.

    Supports:
    - RandomForest classification
    - Rule-based fallback when no trained model is available
    - Model save/load via joblib
    - Retraining from accumulated feedback
    """

    _instance: Optional["MLEngine"] = None

    @classmethod
    def get_instance(cls) -> "MLEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self.model: Optional[RandomForestClassifier] = None
        self.label_map: Dict[int, str] = {}  # int label -> template name
        self.reverse_label_map: Dict[str, int] = {}  # template name -> int label
        self._load_model()

    # ── Model Persistence ────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Load a previously trained model from disk if available."""
        model_path = settings.ML_MODEL_PATH
        if os.path.exists(model_path):
            try:
                data = joblib.load(model_path)
                self.model = data["model"]
                self.label_map = data["label_map"]
                self.reverse_label_map = {v: k for k, v in self.label_map.items()}
                logger.info(f"ML model loaded from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load ML model: {e}")
                self.model = None
        else:
            logger.info("No pre-trained ML model found. Will use rule-based fallback.")

    def save_model(self) -> None:
        """Persist the trained model and label maps to disk."""
        model_path = settings.ML_MODEL_PATH
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "label_map": self.label_map},
            model_path,
        )
        logger.info(f"ML model saved to {model_path}")

    # ── Classification ───────────────────────────────────────────────────

    def classify(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Classify a dataset into a template.
        Uses ML model if available and confident; otherwise falls back to rules.

        Args:
            features: Dict with keys matching ML_FEATURES.

        Returns:
            Dict with 'template', 'confidence', and 'method'.
        """
        # Try ML classification first
        if self.model is not None:
            result = self._classify_ml(features)
            if result["confidence"] >= settings.ML_CLASSIFICATION_THRESHOLD:
                return result
            logger.info(
                f"ML confidence {result['confidence']:.2f} below threshold "
                f"{settings.ML_CLASSIFICATION_THRESHOLD}. Falling back to rules."
            )

        # Rule-based fallback
        return self._classify_rules(features)

    def _classify_ml(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Run the RandomForest classifier on the feature vector."""
        feature_vector = np.array(
            [features.get(f, 0.0) for f in ML_FEATURES]
        ).reshape(1, -1)

        prediction = self.model.predict(feature_vector)[0]
        probabilities = self.model.predict_proba(feature_vector)[0]
        confidence = float(np.max(probabilities))
        template = self.label_map.get(int(prediction), "unknown")

        return {
            "template": template,
            "confidence": round(confidence, 4),
            "method": "ml",
        }

    def _classify_rules(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Rule-based classification using the template definitions.
        Scores each template based on how many core/optional fields are present.
        """
        scores: Dict[str, float] = {}

        for template_name, template_def in TEMPLATES.items():
            score = 0.0
            core_fields = template_def.get("core_fields", [])
            optional_fields = template_def.get("optional_fields", [])

            # Core field presence (weighted heavily)
            for field in core_fields:
                feature_key = f"has_{field}"
                if feature_key in features and features[feature_key] > 0:
                    score += 3.0
                elif field == "date" and features.get("num_date_columns", 0) > 0:
                    score += 2.0
                elif field == "employee_id" and features.get("has_employee_id", 0) > 0:
                    score += 3.0

            # Optional field presence
            for field in optional_fields:
                feature_key = f"has_{field}"
                if feature_key in features and features[feature_key] > 0:
                    score += 1.0

            # Revenue-specific heuristic for sales
            if template_name == "sales" and features.get("has_revenue", 0) > 0:
                score += 2.0

            # Cost-specific heuristic for finance
            if template_name == "finance" and features.get("has_cost", 0) > 0:
                score += 2.0

            scores[template_name] = score

        if not scores or max(scores.values()) == 0:
            return {"template": "unknown", "confidence": 0.0, "method": "rule_based"}

        best_template = max(scores, key=scores.get)
        total = sum(scores.values())
        confidence = scores[best_template] / total if total > 0 else 0.0

        return {
            "template": best_template,
            "confidence": round(confidence, 4),
            "method": "rule_based",
        }

    # ── Training ─────────────────────────────────────────────────────────

    def train(
        self,
        X: np.ndarray,
        y: List[str],
    ) -> Dict[str, Any]:
        """
        Train (or retrain) the RandomForest classifier.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: List of template labels (e.g., ["sales", "finance", "hr"]).

        Returns:
            Training summary dict.
        """
        # Build label maps
        unique_labels = sorted(set(y))
        self.label_map = {i: label for i, label in enumerate(unique_labels)}
        self.reverse_label_map = {label: i for i, label in enumerate(unique_labels)}

        y_encoded = np.array([self.reverse_label_map[label] for label in y])

        # Train RandomForest
        self.model = RandomForestClassifier(
            n_estimators=settings.ML_N_ESTIMATORS,
            max_depth=settings.ML_MAX_DEPTH,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X, y_encoded)

        # Save model
        self.save_model()

        # Compute training accuracy
        train_accuracy = float(self.model.score(X, y_encoded))

        logger.info(
            f"ML model trained on {len(y)} samples. "
            f"Accuracy: {train_accuracy:.4f}. Labels: {unique_labels}"
        )

        return {
            "samples": len(y),
            "labels": unique_labels,
            "train_accuracy": round(train_accuracy, 4),
            "model_path": settings.ML_MODEL_PATH,
        }
