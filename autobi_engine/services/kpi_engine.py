"""
AutoBI Engine — KPI Execution Engine
Dynamically computes KPI formulas based on the detected template
and the mapped column data.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import KPI_LIBRARY

logger = logging.getLogger("autobi.kpi_engine")


class KPIEngine:
    """
    Computes KPIs from the KPI library for a given template.
    Maps formula tokens to actual DataFrame columns via the column mappings.
    """

    def compute_kpis(
        self,
        df: pd.DataFrame,
        template: str,
        column_mappings: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Compute all KPIs defined for the given template.

        Args:
            df: The dataset DataFrame.
            template: Detected template name.
            column_mappings: List of mapping dicts.

        Returns:
            List of KPI result dicts with 'name', 'formula', 'value', 'error'.
        """
        kpis = KPI_LIBRARY.get(template, [])
        if not kpis:
            logger.info(f"No KPIs defined for template '{template}'.")
            return []

        # Build field -> column name map
        field_to_col: Dict[str, str] = {}
        for m in column_mappings:
            if m.get("mapped_field"):
                field_to_col[m["mapped_field"]] = m["original_column"]

        results: List[Dict[str, Any]] = []

        for kpi in kpis:
            name = kpi["name"]
            formula = kpi["formula"]
            try:
                value = self._evaluate_formula(df, formula, field_to_col)
                results.append({
                    "name": name,
                    "formula": formula,
                    "value": round(value, 4) if value is not None else None,
                    "error": None,
                })
            except Exception as e:
                logger.warning(f"KPI '{name}' computation failed: {e}")
                results.append({
                    "name": name,
                    "formula": formula,
                    "value": None,
                    "error": str(e),
                })

        return results

    def _evaluate_formula(
        self,
        df: pd.DataFrame,
        formula: str,
        field_to_col: Dict[str, str],
    ) -> Optional[float]:
        """
        Parse and evaluate a KPI formula string.
        Supports: SUM(field), COUNT(field), AVG(field), and arithmetic expressions.
        """
        formula_upper = formula.upper().strip()

        # ── SUM(field) ───────────────────────────────────────────────────
        if formula_upper.startswith("SUM(") and formula_upper.endswith(")"):
            field = formula[4:-1].strip().lower()
            col = field_to_col.get(field)
            if col is None or col not in df.columns:
                raise ValueError(f"Field '{field}' not mapped or not in dataset.")
            return float(pd.to_numeric(df[col], errors="coerce").sum())

        # ── COUNT(field) ─────────────────────────────────────────────────
        if formula_upper.startswith("COUNT(") and formula_upper.endswith(")"):
            field = formula[6:-1].strip().lower()
            col = field_to_col.get(field)
            if col is None or col not in df.columns:
                raise ValueError(f"Field '{field}' not mapped or not in dataset.")
            return float(df[col].dropna().count())

        # ── AVG(field) ───────────────────────────────────────────────────
        if formula_upper.startswith("AVG(") and formula_upper.endswith(")"):
            field = formula[4:-1].strip().lower()
            col = field_to_col.get(field)
            if col is None or col not in df.columns:
                raise ValueError(f"Field '{field}' not mapped or not in dataset.")
            return float(pd.to_numeric(df[col], errors="coerce").mean())

        # ── Arithmetic: SUM(a)-SUM(b), SUM(a)+SUM(b) ────────────────────
        # Handle expressions like "SUM(revenue)-SUM(cost)"
        for op_char, op_func in [("+", lambda a, b: a + b), ("-", lambda a, b: a - b)]:
            # Find the operator between two function calls
            parts = self._split_formula(formula, op_char)
            if parts and len(parts) == 2:
                left_val = self._evaluate_formula(df, parts[0].strip(), field_to_col)
                right_val = self._evaluate_formula(df, parts[1].strip(), field_to_col)
                if left_val is not None and right_val is not None:
                    return op_func(left_val, right_val)

        # ── Growth formula: (Current-Previous)/Previous ──────────────────
        if "current" in formula_upper and "previous" in formula_upper:
            # This requires time-series context; return None with explanation
            raise ValueError(
                "Growth formulas require time-series partitioning. "
                "Provide period-based data for computation."
            )

        raise ValueError(f"Unsupported formula: {formula}")

    def _split_formula(self, formula: str, operator: str) -> Optional[List[str]]:
        """
        Split a formula by an operator, respecting parentheses.
        Returns None if the operator is not found at the top level.
        """
        depth = 0
        for i, ch in enumerate(formula):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == operator and depth == 0 and i > 0:
                return [formula[:i], formula[i + 1:]]
        return None
