"""
AutoBI Engine — AI Engine Service
Handles semantic similarity mapping, header detection, column clustering,
and pattern detection. Uses sentence-transformers for embeddings and
scikit-learn for clustering.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from config import (
    settings,
    MAPPING_DICTIONARY,
    PATTERN_METRICS,
)

logger = logging.getLogger("autobi.ai_engine")


class AIEngine:
    """
    Singleton AI Engine that provides:
    - Semantic column mapping via sentence-transformers
    - Rule-based fallback mapping via dictionary
    - Header auto-detection
    - Column clustering (KMeans)
    - Pattern / statistical analysis per column
    """

    _instance: Optional["AIEngine"] = None
    _model = None  # Lazy-loaded sentence-transformer model

    @classmethod
    def get_instance(cls) -> "AIEngine":
        """Return the singleton AIEngine instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._embeddings_cache: Dict[str, np.ndarray] = {}

    # ── Lazy model loading ───────────────────────────────────────────────

    def _load_model(self):
        """Load the sentence-transformer model on first use."""
        if AIEngine._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading semantic model: {settings.SEMANTIC_MODEL}")
                AIEngine._model = SentenceTransformer(settings.SEMANTIC_MODEL)
                logger.info("Semantic model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load semantic model: {e}")
                raise
        return AIEngine._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of texts into embeddings, with caching."""
        model = self._load_model()
        # Check cache
        uncached = [t for t in texts if t not in self._embeddings_cache]
        if uncached:
            embeddings = model.encode(uncached, show_progress_bar=False)
            for text, emb in zip(uncached, embeddings):
                self._embeddings_cache[text] = emb
        return np.array([self._embeddings_cache[t] for t in texts])

    # ══════════════════════════════════════════════════════════════════════
    # 1. HEADER DETECTION
    # ══════════════════════════════════════════════════════════════════════

    def detect_header(self, raw_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Scan the first N rows and score each row for header likelihood.
        Returns the best header row index, confidence, and header values.

        Scoring heuristics:
        - text_over_numeric: row has more text cells than numeric → +weight
        - keyword_match: cells match known mapping dictionary keywords → +weight
        - short_text_bonus: cells are short strings (typical of headers) → +weight
        """
        scan_limit = min(settings.HEADER_SCAN_LIMIT_ROWS, len(raw_df))
        w_text = settings.HEADER_WEIGHT_TEXT_OVER_NUMERIC
        w_keyword = settings.HEADER_WEIGHT_KEYWORD_MATCH
        w_short = settings.HEADER_WEIGHT_SHORT_TEXT_BONUS

        # Flatten all known keywords from the mapping dictionary
        all_keywords = set()
        for synonyms in MAPPING_DICTIONARY.values():
            for s in synonyms:
                all_keywords.add(s.lower().strip())

        scores: List[float] = []

        for row_idx in range(scan_limit):
            row = raw_df.iloc[row_idx]
            score = 0.0
            text_count = 0
            numeric_count = 0

            for cell in row:
                cell_str = str(cell).strip().lower()

                # Check if cell is numeric
                try:
                    float(cell_str)
                    numeric_count += 1
                    continue
                except (ValueError, TypeError):
                    pass

                # It's text
                text_count += 1

                # Keyword match bonus
                normalized = re.sub(r"[^a-z0-9_]", "_", cell_str)
                if normalized in all_keywords or cell_str in all_keywords:
                    score += w_keyword

                # Short text bonus (headers are typically short)
                if 1 <= len(cell_str) <= 40:
                    score += w_short

            # Text over numeric bonus
            if text_count > numeric_count:
                score += w_text * text_count

            scores.append(score)

        if not scores:
            return {"detected_header_row": 0, "confidence": 0.0, "headers": []}

        best_row = int(np.argmax(scores))
        max_score = scores[best_row]
        # Normalize confidence to 0-1 range
        total_possible = len(raw_df.columns) * (w_keyword + w_short) + w_text * len(raw_df.columns)
        confidence = min(max_score / max(total_possible, 1), 1.0)

        headers = [str(c).strip() for c in raw_df.iloc[best_row].values]

        return {
            "detected_header_row": best_row,
            "confidence": round(confidence, 4),
            "headers": headers,
        }

    # ══════════════════════════════════════════════════════════════════════
    # 2. SEMANTIC COLUMN MAPPING
    # ══════════════════════════════════════════════════════════════════════

    def map_columns_semantic(
        self, column_names: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Map dataset column names to canonical fields using semantic similarity.
        Falls back to dictionary matching if similarity is below threshold.
        """
        # Build target labels and their representative texts
        target_fields: List[str] = []
        target_texts: List[str] = []
        for field, synonyms in MAPPING_DICTIONARY.items():
            target_fields.append(field)
            # Use the field name + synonyms as representative text
            target_texts.append(" ".join([field] + synonyms))

        # Encode targets
        target_embeddings = self._encode(target_texts)

        results: List[Dict[str, Any]] = []

        for col in column_names:
            col_clean = col.strip().lower()

            # 1) Try dictionary exact match first
            dict_match = self._dictionary_match(col_clean)
            if dict_match:
                results.append({
                    "original_column": col,
                    "mapped_field": dict_match,
                    "similarity_score": 1.0,
                    "mapping_method": "dictionary",
                })
                continue

            # 2) Semantic similarity
            col_embedding = self._encode([col_clean])
            similarities = cosine_similarity(col_embedding, target_embeddings)[0]
            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score >= settings.SEMANTIC_THRESHOLD:
                results.append({
                    "original_column": col,
                    "mapped_field": target_fields[best_idx],
                    "similarity_score": round(best_score, 4),
                    "mapping_method": "semantic",
                })
            else:
                # No confident match
                results.append({
                    "original_column": col,
                    "mapped_field": None,
                    "similarity_score": round(best_score, 4),
                    "mapping_method": "unmatched",
                })

        return results

    def _dictionary_match(self, col_name: str) -> Optional[str]:
        """Check if a column name exactly matches any synonym in the mapping dictionary."""
        normalized = re.sub(r"[^a-z0-9_]", "_", col_name.lower().strip())
        for field, synonyms in MAPPING_DICTIONARY.items():
            if normalized == field or normalized in [s.lower() for s in synonyms]:
                return field
        return None

    # ══════════════════════════════════════════════════════════════════════
    # 3. PATTERN DETECTION / STATISTICAL ANALYSIS
    # ══════════════════════════════════════════════════════════════════════

    def analyze_patterns(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Compute statistical profile for each column:
        dtype, null_ratio, unique_ratio, negative_ratio, mean, std, min, max.
        """
        results: List[Dict[str, Any]] = []
        n_rows = len(df)

        for col in df.columns:
            series = df[col]
            profile: Dict[str, Any] = {"column": str(col)}

            # Determine dtype category
            if pd.api.types.is_numeric_dtype(series):
                profile["dtype"] = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(series):
                profile["dtype"] = "date"
            else:
                # Try to parse as date
                try:
                    pd.to_datetime(series.dropna().head(20))
                    profile["dtype"] = "date"
                except (ValueError, TypeError):
                    profile["dtype"] = "text"

            # Null ratio
            profile["null_ratio"] = round(series.isna().sum() / max(n_rows, 1), 4)

            # Unique ratio
            profile["unique_ratio"] = round(series.nunique() / max(n_rows, 1), 4)

            # Numeric-specific metrics
            if profile["dtype"] == "numeric":
                numeric_vals = pd.to_numeric(series, errors="coerce").dropna()
                profile["negative_ratio"] = round(
                    (numeric_vals < 0).sum() / max(len(numeric_vals), 1), 4
                )
                profile["mean"] = round(float(numeric_vals.mean()), 4) if len(numeric_vals) > 0 else None
                profile["std"] = round(float(numeric_vals.std()), 4) if len(numeric_vals) > 0 else None
                profile["min_val"] = round(float(numeric_vals.min()), 4) if len(numeric_vals) > 0 else None
                profile["max_val"] = round(float(numeric_vals.max()), 4) if len(numeric_vals) > 0 else None
            else:
                profile["negative_ratio"] = 0.0
                profile["mean"] = None
                profile["std"] = None
                profile["min_val"] = None
                profile["max_val"] = None

            results.append(profile)

        return results

    # ══════════════════════════════════════════════════════════════════════
    # 4. COLUMN CLUSTERING
    # ══════════════════════════════════════════════════════════════════════

    def cluster_columns(
        self,
        df: pd.DataFrame,
        pattern_profiles: List[Dict[str, Any]],
        n_clusters: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Cluster columns based on their statistical profiles using KMeans.
        Returns cluster labels and a summary of which columns belong to each cluster.
        """
        if n_clusters is None:
            n_clusters = min(settings.CLUSTERING_DEFAULT_K, len(df.columns))

        if len(df.columns) < 2:
            return {
                "n_clusters": 1,
                "cluster_labels": {str(df.columns[0]): 0} if len(df.columns) == 1 else {},
                "cluster_summary": {0: [str(c) for c in df.columns]},
            }

        # Build feature matrix from pattern profiles
        feature_names = ["null_ratio", "unique_ratio", "negative_ratio"]
        feature_matrix = []

        for profile in pattern_profiles:
            row = [
                profile.get("null_ratio", 0.0),
                profile.get("unique_ratio", 0.0),
                profile.get("negative_ratio", 0.0),
            ]
            # Encode dtype as numeric
            dtype_map = {"numeric": 1.0, "date": 0.5, "text": 0.0}
            row.append(dtype_map.get(profile.get("dtype", "text"), 0.0))

            # Add mean/std if available (normalized)
            row.append(profile.get("mean", 0.0) or 0.0)
            row.append(profile.get("std", 0.0) or 0.0)

            feature_matrix.append(row)

        X = np.array(feature_matrix, dtype=float)

        # Handle NaN
        X = np.nan_to_num(X, nan=0.0)

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Ensure n_clusters doesn't exceed number of samples
        n_clusters = min(n_clusters, len(X_scaled))

        # KMeans clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # Build result
        col_names = [str(p["column"]) for p in pattern_profiles]
        cluster_labels = {col: int(label) for col, label in zip(col_names, labels)}

        cluster_summary: Dict[int, List[str]] = {}
        for col, label in cluster_labels.items():
            cluster_summary.setdefault(label, []).append(col)

        return {
            "n_clusters": n_clusters,
            "cluster_labels": cluster_labels,
            "cluster_summary": cluster_summary,
        }

    # ══════════════════════════════════════════════════════════════════════
    # 5. FEATURE EXTRACTION (for ML classifier)
    # ══════════════════════════════════════════════════════════════════════

    def extract_ml_features(
        self,
        df: pd.DataFrame,
        mappings: List[Dict[str, Any]],
        patterns: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """
        Extract the feature vector used by the ML template classifier.
        Features: num_numeric_columns, num_text_columns, num_date_columns,
                  has_revenue, has_cost, has_employee_id,
                  avg_unique_ratio, avg_null_ratio.
        """
        # Count column types
        num_numeric = sum(1 for p in patterns if p["dtype"] == "numeric")
        num_text = sum(1 for p in patterns if p["dtype"] == "text")
        num_date = sum(1 for p in patterns if p["dtype"] == "date")

        # Check mapped fields
        mapped_fields = {m["mapped_field"] for m in mappings if m["mapped_field"]}
        has_revenue = 1.0 if "revenue" in mapped_fields else 0.0
        has_cost = 1.0 if "cost" in mapped_fields else 0.0
        has_employee_id = 1.0 if "employee_id" in mapped_fields else 0.0

        # Average ratios
        unique_ratios = [p["unique_ratio"] for p in patterns]
        null_ratios = [p["null_ratio"] for p in patterns]
        avg_unique = np.mean(unique_ratios) if unique_ratios else 0.0
        avg_null = np.mean(null_ratios) if null_ratios else 0.0

        return {
            "num_numeric_columns": float(num_numeric),
            "num_text_columns": float(num_text),
            "num_date_columns": float(num_date),
            "has_revenue": has_revenue,
            "has_cost": has_cost,
            "has_employee_id": has_employee_id,
            "avg_unique_ratio": round(float(avg_unique), 4),
            "avg_null_ratio": round(float(avg_null), 4),
        }
