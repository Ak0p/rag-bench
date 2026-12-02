from __future__ import annotations

from pathlib import Path

import pytest

from contracts.schemas import RESULT_COLUMNS, GoldSpan, Query, read_documents
from contracts.validate import (
    ContractError,
    validate_gold_span,
    validate_query,
    validate_result_row,
)


def _row() -> dict:
    return {
        "corpus": "fixture",
        "arm": "a",
        "qid": "q1",
        "seed": 0,
        "chunker": "per_job",
        "graph_variant": "exact",
        "recall@5": 1.0,
        "recall@10": 1.0,
        "recall@budget": 1.0,
        "recall_of_cited": 1.0,
        "mrr": 1.0,
        "ndcg": 1.0,
        "answer": "answer",
        "f1": 1.0,
        "acc": 1.0,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "server_tokens": 0,
        "index_cost_tokens": 0,
        "index_cost_seconds": 0.1,
        "latency_ms": 1.0,
        "tool_calls": 1,
        "stop_reason": "final",
    }


def test_valid_row_has_exact_documented_columns() -> None:
    row = _row()
    assert set(row) == set(RESULT_COLUMNS)
    validate_result_row(row)


def test_missing_column_is_rejected() -> None:
    row = _row()
    del row["recall@5"]
    with pytest.raises(ContractError, match="columns mismatch"):
        validate_result_row(row)


def test_out_of_range_metric_is_rejected() -> None:
    row = _row()
    row["recall@5"] = 1.2
    with pytest.raises(ContractError, match=r"\[0, 1\]"):
        validate_result_row(row)


def test_unknown_stop_reason_is_rejected() -> None:
    row = _row()
    row["stop_reason"] = "gave_up"
    with pytest.raises(ContractError, match="stop_reason"):
        validate_result_row(row)


def test_gold_span_beyond_document_is_rejected(processed_root: Path) -> None:
    docs = read_documents(processed_root / "fixture_text" / "docs.jsonl")
    doc = next(iter(docs))
    span = GoldSpan(doc_id=doc.doc_id, start_line=1, end_line=10_000)
    with pytest.raises(ContractError, match="exceeds"):
        validate_gold_span(span, docs)


def test_query_requires_gold_spans() -> None:
    query = Query(
        qid="q",
        question="q?",
        answer="a",
        hop_count=1,
        category="test",
        gold_spans=(),
    )
    with pytest.raises(ContractError, match="gold span"):
        validate_query(query)
