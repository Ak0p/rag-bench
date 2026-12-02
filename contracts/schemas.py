"""Frozen artefact contracts.

These dataclasses are intentionally boring: JSONL and Parquet are the storage
formats, so the code converts to/from plain dictionaries at the boundary.
Changing a field here is a contract change; update CONTRACTS.md too.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ARM_NAMES = ("bm25", "a", "b", "c", "d", "s")
STOP_REASONS = ("final", "budget_exhausted", "max_tool_calls", "error")
EDGE_KINDS = (
    "include",
    "extends",
    "reference",
    "needs",
    "stage",
    "variable",
    "artifact",
    "trigger",
    "semantic_similar",
)

# The first ten are the documented experiment row.  The rest are metadata and
# accounting columns that CONTRACTS.md also freezes: without chunker and
# graph_variant a parquet row cannot be traced back to the configuration that
# produced it, and server_tokens is required by invariant 4.
RESULT_COLUMNS = (
    "corpus",
    "arm",
    "qid",
    "seed",
    "chunker",
    "graph_variant",
    "recall@5",
    "recall@10",
    "recall@budget",
    "recall_of_cited",
    "mrr",
    "ndcg",
    "answer",
    "f1",
    "acc",
    "prompt_tokens",
    "completion_tokens",
    "server_tokens",
    "index_cost_tokens",
    "index_cost_seconds",
    "latency_ms",
    "tool_calls",
    "stop_reason",
)

METRIC_COLUMNS = (
    "recall@5",
    "recall@10",
    "recall@budget",
    "recall_of_cited",
    "mrr",
    "ndcg",
    "f1",
    "acc",
)


@dataclass(frozen=True)
class GoldSpan:
    doc_id: str
    start_line: int
    end_line: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Query:
    qid: str
    question: str
    answer: str
    hop_count: int
    category: str
    gold_spans: tuple[GoldSpan, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "answer": self.answer,
            "hop_count": self.hop_count,
            "category": self.category,
            "gold_spans": [s.to_dict() for s in self.gold_spans],
        }


@dataclass(frozen=True)
class Document:
    doc_id: str
    repo: str
    commit: str
    path: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start_line: int
    end_line: int
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "text": self.text,
            "meta": self.meta,
        }


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    doc_id: str
    start_line: int
    end_line: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    name: str
    source: dict[str, Any]  # {doc_id, start_line, end_line}
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str
    source: dict[str, Any]  # {doc_id, start_line, end_line}
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolutionStep:
    node_id: str
    via: str | None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IndexCost:
    seconds: float
    tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def read_documents(path: Path) -> list[Document]:
    return [Document(**row) for row in read_jsonl(path)]


def read_chunks(path: Path) -> list[Chunk]:
    rows = []
    for row in read_jsonl(path):
        rows.append(
            Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                text=row["text"],
                meta=dict(row.get("meta") or {}),
            )
        )
    return rows


def read_queries(path: Path) -> list[Query]:
    queries = []
    for row in read_jsonl(path):
        queries.append(
            Query(
                qid=row["qid"],
                question=row["question"],
                answer=row["answer"],
                hop_count=int(row["hop_count"]),
                category=row["category"],
                gold_spans=tuple(GoldSpan(**span) for span in row["gold_spans"]),
            )
        )
    return queries


StopReason = Literal["final", "budget_exhausted", "max_tool_calls", "error"]
