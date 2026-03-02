"""
AutoBI Engine — Validation Engine
Enforces template-specific mandatory fields, data quality checks,
and generates structured error/warning reports.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from config import VALIDATION_RULES, TEMPLATES

logger = logging.getLogger("autobi.validation")


class ValidationEngine:
    """
    Validates a processed dataset against template-specific rules.
    Produces structured error and warning reports.
    """

    def validate(
        self,
        df: pd.DataFrame,
        template: str,
        column_mappings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Run all validation checks for the given template.

        Args:
            df: The dataset DataFrame (with original column names).
            template: Detected template name (e.g., "sales").
            column_mappings: List of mapping dicts with 'original_column' and 'mapped_field'.

        Returns:
            Dict with 'error_count', 'warning_count', 'errors', 'warnings'.
        """
        errors: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []

        # Build reverse map: mapped_field -> original_column
        field_to_col: Dict[str, str] = {}
        for m in column_mappings:
            if m.get("mapped_field"):
                field_to_col[m["mapped_field"]] = m["original_column"]

        # ── 1. Mandatory field checks ────────────────────────────────────
        rules = VALIDATION_RULES.get(template, {})
        mandatory = rules.get("mandatory", [])

        # Also check template core_fields as mandatory
        template_def = TEMPLATES.get(template, {})
        core_fields = template_def.get("core_fields", [])
        all_mandatory = list(set(mandatory + core_fields))

        for field in all_mandatory:
            if field not in field_to_col:
                errors.append({
                    "field": field,
                    "error_type": "missing_mandatory_field",
                    "message": f"Mandatory field '{field}' was not mapped to any column.",
                    "row_indices": None,
                })
            else:
                # Check for null values in mandatory columns
                col_name = field_to_col[field]
                if col_name in df.columns:
                    null_indices = df[df[col_name].isna()].index.tolist()
                    if null_indices:
                        warnings.append({
                            "field": field,
                            "warning_type": "null_values_in_mandatory",
                            "message": (
                                f"Mandatory field '{field}' (column '{col_name}') "
                                f"has {len(null_indices)} null values."
                            ),
                        })

        # ── 2. Non-negative checks ──────────────────────────────────────
        non_negative_fields = rules.get("non_negative", [])
        for field in non_negative_fields:
            if field in field_to_col:
                col_name = field_to_col[field]
                if col_name in df.columns:
                    numeric_series = pd.to_numeric(df[col_name], errors="coerce")
                    negative_mask = numeric_series < 0
                    negative_indices = df[negative_mask].index.tolist()
                    if negative_indices:
                        errors.append({
                            "field": field,
                            "error_type": "negative_values",
                            "message": (
                                f"Field '{field}' (column '{col_name}') contains "
                                f"{len(negative_indices)} negative values."
                            ),
                            "row_indices": negative_indices[:50],  # Cap at 50 for readability
                        })

        # ── 3. Data quality warnings ─────────────────────────────────────
        for col in df.columns:
            null_ratio = df[col].isna().sum() / max(len(df), 1)
            if null_ratio > 0.5:
                warnings.append({
                    "field": str(col),
                    "warning_type": "high_null_ratio",
                    "message": f"Column '{col}' has {null_ratio:.1%} null values.",
                })

        # ── 4. Duplicate row check ──────────────────────────────────────
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            warnings.append({
                "field": "__all__",
                "warning_type": "duplicate_rows",
                "message": f"Dataset contains {dup_count} duplicate rows.",
            })

        return {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors,
            "warnings": warnings,
        }
