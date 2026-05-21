"""Ensure project root is on sys.path for Airflow task imports."""

import os
import sys

PIPELINE_ROOT = os.environ.get("PIPELINE_ROOT", "/opt/airflow/project")
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)
