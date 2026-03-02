"""
AutoBI Engine — Power BI Integration Service
Handles authentication, dataset creation, data push, refresh triggers,
and dashboard URL retrieval via the Power BI REST API.
"""

import logging
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from config import settings

logger = logging.getLogger("autobi.powerbi")

# Power BI REST API endpoints
TOKEN_URL = "https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
DATASETS_URL = "{base}/groups/{workspace}/datasets"
ROWS_URL = "{base}/groups/{workspace}/datasets/{dataset_id}/tables/{table}/rows"
REFRESH_URL = "{base}/groups/{workspace}/datasets/{dataset_id}/refreshes"
REPORTS_URL = "{base}/groups/{workspace}/reports"


class PowerBIService:
    """
    Integrates with Power BI REST API to:
    1. Authenticate via OAuth2 client credentials
    2. Create or update datasets
    3. Push cleaned data rows
    4. Trigger dataset refresh
    5. Return dashboard/report URL
    """

    def __init__(self) -> None:
        self.access_token: Optional[str] = None
        self.base_url = settings.POWERBI_API_BASE

    # ── Authentication ───────────────────────────────────────────────────

    async def authenticate(self) -> str:
        """
        Obtain an OAuth2 access token using client credentials flow.
        Returns the access token string.
        """
        if not settings.POWERBI_CLIENT_ID or not settings.POWERBI_TENANT_ID:
            raise ValueError(
                "Power BI credentials not configured. "
                "Set POWERBI_CLIENT_ID, POWERBI_CLIENT_SECRET, and POWERBI_TENANT_ID."
            )

        url = TOKEN_URL.format(tenant_id=settings.POWERBI_TENANT_ID)
        payload = {
            "grant_type": "client_credentials",
            "client_id": settings.POWERBI_CLIENT_ID,
            "client_secret": settings.POWERBI_CLIENT_SECRET,
            "scope": "https://analysis.windows.net/powerbi/api/.default",
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, data=payload)
            response.raise_for_status()
            data = response.json()
            self.access_token = data["access_token"]
            logger.info("Power BI authentication successful.")
            return self.access_token

    def _headers(self) -> Dict[str, str]:
        """Return authorization headers."""
        if not self.access_token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

    # ── Dataset Management ───────────────────────────────────────────────

    async def create_dataset(
        self,
        dataset_name: str,
        table_name: str,
        columns: List[Dict[str, str]],
    ) -> str:
        """
        Create a push dataset in Power BI.

        Args:
            dataset_name: Name for the dataset.
            table_name: Name for the table within the dataset.
            columns: List of {"name": "col_name", "dataType": "String|Int64|Double|DateTime"}.

        Returns:
            The created dataset ID.
        """
        url = DATASETS_URL.format(
            base=self.base_url,
            workspace=settings.POWERBI_WORKSPACE_ID,
        )

        body = {
            "name": dataset_name,
            "defaultMode": "Push",
            "tables": [
                {
                    "name": table_name,
                    "columns": columns,
                }
            ],
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, json=body, headers=self._headers())
            response.raise_for_status()
            dataset_id = response.json()["id"]
            logger.info(f"Power BI dataset created: {dataset_id}")
            return dataset_id

    # ── Data Push ────────────────────────────────────────────────────────

    async def push_rows(
        self,
        dataset_id: str,
        table_name: str,
        df: pd.DataFrame,
        batch_size: int = 10000,
    ) -> int:
        """
        Push DataFrame rows to a Power BI push dataset in batches.

        Args:
            dataset_id: The Power BI dataset ID.
            table_name: Target table name.
            df: DataFrame to push.
            batch_size: Number of rows per API call.

        Returns:
            Total rows pushed.
        """
        url = ROWS_URL.format(
            base=self.base_url,
            workspace=settings.POWERBI_WORKSPACE_ID,
            dataset_id=dataset_id,
            table=table_name,
        )

        # Convert DataFrame to list of dicts, handling NaN
        records = df.where(df.notna(), None).to_dict(orient="records")
        total_pushed = 0

        async with httpx.AsyncClient(timeout=60) as client:
            for i in range(0, len(records), batch_size):
                batch = records[i : i + batch_size]
                body = {"rows": batch}
                response = await client.post(url, json=body, headers=self._headers())
                response.raise_for_status()
                total_pushed += len(batch)
                logger.info(f"Pushed {total_pushed}/{len(records)} rows to Power BI.")

        return total_pushed

    # ── Refresh ──────────────────────────────────────────────────────────

    async def trigger_refresh(self, dataset_id: str) -> bool:
        """Trigger a dataset refresh in Power BI."""
        url = REFRESH_URL.format(
            base=self.base_url,
            workspace=settings.POWERBI_WORKSPACE_ID,
            dataset_id=dataset_id,
        )

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, headers=self._headers())
            if response.status_code in (200, 202):
                logger.info(f"Power BI refresh triggered for dataset {dataset_id}.")
                return True
            logger.warning(f"Power BI refresh returned status {response.status_code}.")
            return False

    # ── Dashboard URL ────────────────────────────────────────────────────

    async def get_dashboard_url(self, report_name: Optional[str] = None) -> Optional[str]:
        """
        Retrieve the embed URL for a report in the workspace.
        If report_name is given, find that specific report; otherwise return the first.
        """
        url = REPORTS_URL.format(
            base=self.base_url,
            workspace=settings.POWERBI_WORKSPACE_ID,
        )

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(url, headers=self._headers())
            response.raise_for_status()
            reports = response.json().get("value", [])

        if not reports:
            return None

        if report_name:
            for r in reports:
                if r.get("name", "").lower() == report_name.lower():
                    return r.get("webUrl")

        # Return first report URL
        return reports[0].get("webUrl")

    # ── Convenience: full pipeline ───────────────────────────────────────

    async def publish_dataset(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        table_name: str = "FactData",
    ) -> Dict[str, Any]:
        """
        Full Power BI publish pipeline:
        1. Authenticate
        2. Create dataset
        3. Push data
        4. Trigger refresh
        5. Return dashboard URL

        Returns summary dict.
        """
        try:
            await self.authenticate()

            # Infer Power BI column types from DataFrame
            columns = []
            for col in df.columns:
                dtype = df[col].dtype
                if pd.api.types.is_integer_dtype(dtype):
                    pbi_type = "Int64"
                elif pd.api.types.is_float_dtype(dtype):
                    pbi_type = "Double"
                elif pd.api.types.is_datetime64_any_dtype(dtype):
                    pbi_type = "DateTime"
                else:
                    pbi_type = "String"
                columns.append({"name": str(col), "dataType": pbi_type})

            dataset_id = await self.create_dataset(dataset_name, table_name, columns)
            rows_pushed = await self.push_rows(dataset_id, table_name, df)
            refresh_ok = await self.trigger_refresh(dataset_id)
            dashboard_url = await self.get_dashboard_url()

            return {
                "success": True,
                "dataset_id": dataset_id,
                "rows_pushed": rows_pushed,
                "refresh_triggered": refresh_ok,
                "dashboard_url": dashboard_url,
            }

        except Exception as e:
            logger.error(f"Power BI publish failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "dashboard_url": None,
            }
