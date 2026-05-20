"""Custom Airflow hook for Databricks."""

from airflow.hooks.base import BaseHook


class DatabricksCustomHook(BaseHook):
    """Hook for Databricks workspace interactions."""

    conn_name_attr = "databricks_conn_id"
    default_conn_name = "databricks_default"
    conn_type = "databricks"
    hook_name = "Databricks"

    def __init__(self, databricks_conn_id: str = default_conn_name) -> None:
        super().__init__()
        self.databricks_conn_id = databricks_conn_id
