"""
AutoBI Engine — Processing Orchestrator
Coordinates the full pipeline: header detection → semantic mapping →
pattern analysis → clustering → ML classification → validation →
KPI computation → Power BI push.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from services.ai_engine import AIEngine
from services.ml_engine import MLEngine
from services.validation_engine import ValidationEngine
from services.kpi_engine import KPIEngine
from services.powerbi import PowerBIService
from utils.file_handler import read_file_to_dataframe, read_raw_rows

logger = logging.getLogger("autobi.processing")


class ProcessingOrchestrator:
    """
    Runs the full AutoBI processing pipeline on an uploaded file.
    Each step produces structured results that are aggregated into
    the final ProcessingResponse.
    """

    def __init__(self) -> None:
        self.ai_engine = AIEngine.get_instance()
        self.ml_engine = MLEngine.get_instance()
        self.validation_engine = ValidationEngine()
        self.kpi_engine = KPIEngine()
        self.powerbi_service = PowerBIService()

    async def run_pipeline(
        self,
        file_path: str,
        push_to_powerbi: bool = False,
        dataset_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full processing pipeline.

        Args:
            file_path: Path to the uploaded file on disk.
            push_to_powerbi: Whether to push results to Power BI.
            dataset_name: Name for the Power BI dataset (if pushing).

        Returns:
            Complete pipeline results dict.
        """
        logger.info(f"Starting pipeline for: {file_path}")

        # ── Step 1: Header Detection ─────────────────────────────────────
        logger.info("Step 1: Header Detection")
        raw_df = read_raw_rows(file_path, n_rows=25)
        header_result = self.ai_engine.detect_header(raw_df)
        header_row = header_result["detected_header_row"]

        # Re-read with detected header
        df = read_file_to_dataframe(file_path, header_row=header_row)
        logger.info(f"  Header row: {header_row}, columns: {list(df.columns)}")

        # ── Step 2: Semantic Column Mapping ──────────────────────────────
        logger.info("Step 2: Semantic Column Mapping")
        column_names = [str(c) for c in df.columns]
        mappings = self.ai_engine.map_columns_semantic(column_names)
        logger.info(f"  Mapped {len(mappings)} columns")

        # ── Step 3: Pattern Analysis ─────────────────────────────────────
        logger.info("Step 3: Pattern Analysis")
        patterns = self.ai_engine.analyze_patterns(df)

        # ── Step 4: Column Clustering ────────────────────────────────────
        logger.info("Step 4: Column Clustering")
        clustering = self.ai_engine.cluster_columns(df, patterns)

        # ── Step 5: ML Classification ────────────────────────────────────
        logger.info("Step 5: ML Classification")
        ml_features = self.ai_engine.extract_ml_features(df, mappings, patterns)
        classification = self.ml_engine.classify(ml_features)
        template = classification["template"]
        logger.info(f"  Template: {template} (confidence: {classification['confidence']})")

        # ── Step 6: Validation ───────────────────────────────────────────
        logger.info("Step 6: Validation")
        validation = self.validation_engine.validate(df, template, mappings)

        # ── Step 7: KPI Computation ──────────────────────────────────────
        logger.info("Step 7: KPI Computation")
        kpi_results = self.kpi_engine.compute_kpis(df, template, mappings)

        # ── Step 8: Power BI Push (optional) ─────────────────────────────
        dashboard_url = None
        if push_to_powerbi:
            logger.info("Step 8: Power BI Push")
            pbi_result = await self.powerbi_service.publish_dataset(
                df=df,
                dataset_name=dataset_name or f"AutoBI_{template}",
            )
            dashboard_url = pbi_result.get("dashboard_url")
        else:
            logger.info("Step 8: Power BI Push (skipped)")

        # ── Assemble results ─────────────────────────────────────────────
        return {
            "header_detection": header_result,
            "column_mappings": mappings,
            "pattern_analysis": patterns,
            "clustering": clustering,
            "classification": classification,
            "validation": validation,
            "kpi_results": kpi_results,
            "dashboard_url": dashboard_url,
            "dataframe_shape": {"rows": len(df), "columns": len(df.columns)},
        }
