"""Validation for the frozen artefacts and the result rows.

Validation is deliberately explicit rather than pydantic-based: the test that
checks a written row should fail on the same rules a reader of CONTRACTS.md
would apply.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from contracts.schemas import (
    ARM_NAMES,
    EDGE_KINDS,
    METRIC_COLUMNS,
    RESULT_COLUMNS,
    STOP_REASONS,
    Chunk,
    Document,
    Edge,
    GoldSpan,
    Node,
    Query,
)


class ContractError(ValueError):
    """Raised when an artefact violates CONTRACTS.md."""


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ContractError(f"{name} must be >= {minimum}, got {value}")
    return value


def validate_document(doc: Document) -> None:
    for field_name in ("doc_id", "repo", "commit", "path"):
        if not getattr(doc, field_name):
            raise ContractError(f"document.{field_name} must be non-empty")
    if not isinstance(doc.text, str):
        raise ContractError("document.text must be a string")
    if "\r" in doc.text:
        # Keep lines stable; files are normalised to LF before hashing.
        raise ContractError(f"{doc.doc_id}: CRLF document text was not normalised")


def validate_chunk(chunk: Chunk) -> None:
    if not chunk.chunk_id:
        raise ContractError("chunk.chunk_id must be non-empty")
    _require_int(chunk.start_line, "chunk.start_line", minimum=1)
    _require_int(chunk.end_line, "chunk.end_line", minimum=chunk.start_line)
    if not isinstance(chunk.text, str):
        raise ContractError("chunk.text must be a string")
    if not isinstance(chunk.meta, dict):
        raise ContractError("chunk.meta must be an object")
    for key in ("chunker", "n_tokens"):
        if key not in chunk.meta:
            raise ContractError(f"{chunk.chunk_id}: meta.{key} is required")


def validate_gold_span(span: GoldSpan, docs: Iterable[Document] | None = None) -> None:
    if not span.doc_id:
        raise ContractError("gold_span.doc_id must be non-empty")
    _require_int(span.start_line, "gold_span.start_line", minimum=1)
    _require_int(span.end_line, "gold_span.end_line", minimum=span.start_line)
    if docs is not None:
        doc = next((d for d in docs if d.doc_id == span.doc_id), None)
        if doc is None:
            raise ContractError(f"gold span references unknown doc_id {span.doc_id!r}")
        n_lines = len(doc.text.splitlines())
        if span.end_line > n_lines:
            raise ContractError(f"gold span {span} exceeds {doc.doc_id} ({n_lines} lines)")


def validate_query(query: Query, docs: Iterable[Document] | None = None) -> None:
    for field_name in ("qid", "question", "answer", "category"):
        if not getattr(query, field_name):
            raise ContractError(f"query.{field_name} must be non-empty")
    _require_int(query.hop_count, "query.hop_count", minimum=1)
    if not query.gold_spans:
        raise ContractError(f"{query.qid}: at least one gold span is required")
    for span in query.gold_spans:
        validate_gold_span(span, docs)


def validate_node(node: Node) -> None:
    if node.kind not in {
        "job",
        "template",
        "file",
        "variable",
        "stage",
        "artifact",
        "trigger",
        "doc",
        "concept",
    }:
        raise ContractError(f"unknown node kind {node.kind!r}")
    for key in ("doc_id", "start_line", "end_line"):
        if key not in node.source:
            raise ContractError(f"node {node.id}: source.{key} missing")


def validate_edge(edge: Edge) -> None:
    if edge.kind not in EDGE_KINDS:
        raise ContractError(f"unknown edge kind {edge.kind!r}")
    for key in ("doc_id", "start_line", "end_line"):
        if key not in edge.source:
            raise ContractError(f"edge {edge.src}->{edge.dst}: source.{key} missing")


def validate_result_row(row: Mapping[str, Any]) -> None:
    missing = [c for c in RESULT_COLUMNS if c not in row]
    extra = [c for c in row if c not in RESULT_COLUMNS]
    if missing or extra:
        raise ContractError(f"result row columns mismatch: missing={missing} extra={extra}")

    if row["arm"] not in ARM_NAMES:
        raise ContractError(f"unknown arm {row['arm']!r}")
    if row["stop_reason"] not in STOP_REASONS:
        raise ContractError(f"unknown stop_reason {row['stop_reason']!r}")
    if not isinstance(row["corpus"], str) or not row["corpus"]:
        raise ContractError("corpus must be a non-empty string")
    if not isinstance(row["qid"], str) or not row["qid"]:
        raise ContractError("qid must be a non-empty string")
    _require_int(row["seed"], "seed", minimum=0)
    _require_int(row["tool_calls"], "tool_calls", minimum=0)
    for name in (
        "prompt_tokens",
        "completion_tokens",
        "server_tokens",
        "index_cost_tokens",
    ):
        _require_int(row[name], name, minimum=0)
    index_seconds = row["index_cost_seconds"]
    if not isinstance(index_seconds, (int, float)) or isinstance(index_seconds, bool):
        raise ContractError("index_cost_seconds must be numeric")
    if index_seconds < 0:
        raise ContractError("index_cost_seconds must be >= 0")
    latency = row["latency_ms"]
    if not isinstance(latency, (int, float)) or isinstance(latency, bool):
        raise ContractError("latency_ms must be numeric")
    if latency < 0:
        raise ContractError("latency_ms must be >= 0")
    if not isinstance(row["answer"], str):
        raise ContractError("answer must be a string")
    for name in METRIC_COLUMNS:
        value = row[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ContractError(f"{name} must be numeric")
        if not math.isfinite(float(value)):
            raise ContractError(f"{name} must be finite")
        if not 0.0 <= float(value) <= 1.0:
            raise ContractError(f"{name} must be in [0, 1], got {value!r}")


def validate_rows(rows: Iterable[Mapping[str, Any]]) -> None:
    for index, row in enumerate(rows):
        try:
            validate_result_row(row)
        except ContractError as exc:
            raise ContractError(f"row {index}: {exc}") from exc
