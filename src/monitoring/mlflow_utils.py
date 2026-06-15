"""MLflow logging utilities for AlphaQuery."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pathlib import Path


def log_query_run(
    question: str,
    result: Dict[str, Any],
    filters: Optional[Dict[str, Any]] = None,
) -> None:
    """Log one query run to MLflow."""
    return


def log_evaluation_summary(
    summary: Dict[str, Any],
    results: List[Dict[str, Any]],
    evaluation_csv_path: Optional[Path] = None,
    ragas_summary: Optional[Dict[str, float]] = None,
    ragas_json_path: Optional[Path] = None,
) -> None:
    """Log evaluation summary and artifacts to MLflow.

    Args:
        summary: Aggregated baseline evaluation summary.
        results: Per-question evaluation results.
        evaluation_csv_path: Optional CSV artifact path for per-question results.
        ragas_summary: Optional aggregated RAGAS summary.
        ragas_json_path: Optional JSON artifact path for saved RAGAS results.
    """
    return