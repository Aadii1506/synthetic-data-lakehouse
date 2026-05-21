"""Add project root to sys.path for DAG task imports."""

import os
import sys

_ROOT = os.environ.get(
    "PIPELINE_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
