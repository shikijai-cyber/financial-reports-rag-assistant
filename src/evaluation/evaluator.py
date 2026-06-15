"""Gold set evaluator for AlphaQuery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.evaluation.metrics import (
    answer_passes,
    document_hit,
    document_precision,
    page_hit,
    supporting_page_precision,
    token_overlap_score,
)
from src.evaluation.ragas_evaluator import run_ragas_evaluation, save_ragas_results
from src.monitoring.mlflow_utils import log_evaluation_summary
from src.rag.chain import answer_question
from src.utils.config import load_config


def load_gold_set(path: str) -> List[Dict[str, Any]]:
    """Load evaluation gold set JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_example(example: Dict[str, Any], strategy: str) -> Dict[str, Any]:
    """Evaluate one gold-set example with one retrieval strategy."""
    filters = example.get("filters", {})

    result = answer_question(
        question=example["question"],
        publisher=filters.get("publisher"),
        year=filters.get("year"),
        document_name=filters.get("document_name"),
        retrieval_strategy=strategy,
    )

    predicted_answer = result["answer"]
    retrieved_docs = result["retrieved_docs"]

    overlap = token_overlap_score(example["expected_answer"], predicted_answer)
    answer_ok = answer_passes(example["expected_answer"], predicted_answer)
    doc_ok = document_hit(example["expected_document"], retrieved_docs)
    page_ok = page_hit(example["expected_pages"], retrieved_docs)

    return {
        "id": example["id"],
        "strategy": strategy,
        "query_type": example.get("query_type", "general"),
        "question": example["question"],
        "expected_answer": example["expected_answer"],
        "expected_document": example["expected_document"],
        "expected_pages": example["expected_pages"],
        "predicted_answer": predicted_answer,
        "retrieved_contexts": [doc.page_content for doc in retrieved_docs],
        "retrieved_sources": [doc.metadata for doc in retrieved_docs],
        "citations": result["citations"],
        "latency_seconds": result["latency_seconds"],
        "retrieved_chunk_count": len(retrieved_docs),
        "document_hit": doc_ok,
        "page_hit": page_ok,
        "document_precision": round(document_precision(example["expected_document"], retrieved_docs), 3),
        "supporting_page_precision": round(
            supporting_page_precision(
                example["expected_document"], example["expected_pages"], retrieved_docs
            ),
            3,
        ),
        "token_overlap_score": round(overlap, 3),
        "answer_pass": answer_ok,
    }


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize evaluation results overall and by strategy."""
    summary: Dict[str, Any] = {"total_rows": len(results)}

    strategies = sorted({result["strategy"] for result in results})
    for strategy in strategies:
        strategy_results = [result for result in results if result["strategy"] == strategy]
        total = len(strategy_results)
        prefix = f"{strategy}_"
        summary.update(
            {
                f"{prefix}questions": total,
                f"{prefix}document_hit_rate": round(
                    sum(r["document_hit"] for r in strategy_results) / total, 3
                ),
                f"{prefix}page_hit_rate": round(
                    sum(r["page_hit"] for r in strategy_results) / total, 3
                ),
                f"{prefix}avg_document_precision": round(
                    sum(r["document_precision"] for r in strategy_results) / total, 3
                ),
                f"{prefix}avg_supporting_page_precision": round(
                    sum(r["supporting_page_precision"] for r in strategy_results) / total,
                    3,
                ),
                f"{prefix}answer_pass_rate": round(
                    sum(r["answer_pass"] for r in strategy_results) / total, 3
                ),
                f"{prefix}avg_token_overlap": round(
                    sum(r["token_overlap_score"] for r in strategy_results) / total, 3
                ),
                f"{prefix}avg_latency_seconds": round(
                    sum(r["latency_seconds"] for r in strategy_results) / total, 3
                ),
            }
        )

    return summary


def merge_ragas_per_question(
    df: pd.DataFrame,
    ragas_df: Any,
) -> Tuple[pd.DataFrame, List[str]]:
    """Merge per-question RAGAS metrics into the baseline dataframe."""
    if not isinstance(ragas_df, pd.DataFrame):
        try:
            ragas_df = pd.DataFrame(ragas_df)
        except Exception as exc:
            raise TypeError(
                f"ragas_df must be a pandas DataFrame-like object, got {type(ragas_df)}"
            ) from exc

    non_metric_cols = {"question", "answer", "contexts", "ground_truth"}
    ragas_metric_cols = [col for col in ragas_df.columns if col not in non_metric_cols]

    if not ragas_metric_cols:
        return df, []

    ragas_metrics_df = ragas_df[ragas_metric_cols].reset_index(drop=True)
    ragas_metrics_df = ragas_metrics_df.add_prefix("ragas_")
    merged_df = pd.concat([df.reset_index(drop=True), ragas_metrics_df], axis=1)

    return merged_df, list(ragas_metrics_df.columns)


def main() -> None:
    """Run evaluation on the configured gold set."""
    config = load_config()
    evaluation_dir = Path(config["paths"]["evaluation_dir"])
    gold_set_path = evaluation_dir / "gold_set.json"

    gold_set = load_gold_set(str(gold_set_path))
    strategies = config.get("evaluation", {}).get("strategies", ["baseline", "enhanced"])

    results: List[Dict[str, Any]] = []
    for strategy in strategies:
        for example in gold_set:
            results.append(evaluate_example(example, strategy=strategy))

    summary = summarize_results(results)

    ragas_enabled = config.get("evaluation", {}).get("enable_ragas", False)
    ragas_summary: Optional[Dict[str, float]] = None
    ragas_output_path: Optional[Path] = None
    ragas_metric_cols: List[str] = []

    df = pd.DataFrame(results)

    # RAGAS is optional because it requires an LLM judge and adds API latency/cost.
    if ragas_enabled:
        try:
            ragas_summary, ragas_df = run_ragas_evaluation(results)
            df, ragas_metric_cols = merge_ragas_per_question(df, ragas_df)

            ragas_output_path = evaluation_dir / "ragas_results.json"
            save_ragas_results(ragas_summary, ragas_output_path)

            ragas_per_question_path = evaluation_dir / "ragas_per_question.csv"
            ragas_df.to_csv(ragas_per_question_path, index=False)
            print(f"Saved per-question RAGAS results to: {ragas_per_question_path}")
        except Exception as exc:
            print("\n=== RAGAS Evaluation Skipped ===")
            print(f"Reason: {exc}")
            ragas_summary = None

    output_path = evaluation_dir / "evaluation_results.csv"
    df.to_csv(output_path, index=False)

    log_evaluation_summary(
        summary=summary,
        results=results,
        evaluation_csv_path=output_path,
        ragas_summary=ragas_summary,
        ragas_json_path=ragas_output_path,
    )

    print("\n=== Evaluation Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    if ragas_summary:
        print("\n=== RAGAS Summary ===")
        for key, value in ragas_summary.items():
            print(f"{key}: {round(value, 4)}")

    print("\n=== Per-Question Results ===")
    display_cols = [
        "id",
        "strategy",
        "query_type",
        "document_hit",
        "page_hit",
        "document_precision",
        "supporting_page_precision",
        "token_overlap_score",
        "answer_pass",
        "latency_seconds",
    ]
    display_cols.extend(col for col in ragas_metric_cols if col in df.columns)
    print(df[display_cols].to_string(index=False))

    print(f"\nSaved detailed results to: {output_path}")

    if ragas_output_path:
        print(f"Saved RAGAS summary to: {ragas_output_path}")


if __name__ == "__main__":
    main()
