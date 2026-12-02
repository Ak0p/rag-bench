from __future__ import annotations

from pathlib import Path

import pytest

from contracts.schemas import Document, GoldSpan
from contracts.span_to_chunk import span_to_chunk_ids, spans_to_chunk_ids
from corpus.build import load_ci_docs
from corpus.chunks import LineWindowChunker, PerJobChunker, chunk_documents
from corpus.parse_yaml import parse_file, parse_repo

SYNTHETIC = """include:
  - local: '/base.yml'

variables:
  GLOBAL: 'yes'

job_a:
  stage: build
  script:
    - echo a

job_b:
  stage: test
  script:
    - echo b
"""


def _doc() -> Document:
    return Document(
        doc_id="repo@sha:test.yml",
        repo="repo",
        commit="sha",
        path="test.yml",
        text=SYNTHETIC,
    )


def test_per_job_chunks_have_exact_source_lines() -> None:
    doc = _doc()
    parsed = parse_file(doc)
    chunks = PerJobChunker().chunk(doc, parsed)
    by_name = {chunk.meta["name"]: chunk for chunk in chunks}
    assert by_name["job_a"].start_line == 7
    assert by_name["job_a"].end_line == 10
    assert by_name["job_a"].text == "job_a:\n  stage: build\n  script:\n    - echo a"
    assert by_name["job_b"].start_line == 12


def test_span_maps_to_overlapping_per_job_chunks() -> None:
    doc = _doc()
    chunks = PerJobChunker().chunk(doc, parse_file(doc))
    span = GoldSpan(doc_id=doc.doc_id, start_line=10, end_line=12)
    ids = span_to_chunk_ids(span, chunks)
    assert len(ids) == 2
    assert span_to_chunk_ids(GoldSpan(doc.doc_id, 4, 5), chunks) == {
        c.chunk_id for c in chunks if c.meta["name"] == "variables"
    }


def test_line_window_is_independent_of_yaml() -> None:
    doc = _doc()
    chunker = LineWindowChunker(window_lines=4, stride_lines=3)
    chunks = chunker.chunk(doc, None)
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4
    assert chunks[1].start_line == 4
    assert chunks[1].end_line == 7
    span = GoldSpan(doc_id=doc.doc_id, start_line=4, end_line=4)
    assert len(span_to_chunk_ids(span, chunks)) == 2


def test_fixture_gold_spans_map_under_both_chunkers(repo_root: Path) -> None:
    docs, _manifest = load_ci_docs(repo_root / "data" / "raw" / "fixture_ci")
    parsed = parse_repo(docs.values())
    doc_id = "gitlab-ci-utils/gitlab-ci-templates@6237d8dc9a4a:.gitlab-ci.yml"
    doc = docs[doc_id]
    span = GoldSpan(doc_id=doc_id, start_line=18, end_line=44)
    for chunker in (PerJobChunker(), LineWindowChunker()):
        chunks = chunk_documents([doc], chunker, parsed)
        ids = span_to_chunk_ids(span, chunks)
        assert ids, chunker.name
        assert all(
            chunk.doc_id == doc_id and chunk.start_line <= 44 and chunk.end_line >= 18
            for chunk in chunks
            if chunk.chunk_id in ids
        )


def test_spans_to_chunk_ids_is_a_union() -> None:
    doc = _doc()
    chunks = PerJobChunker().chunk(doc, parse_file(doc))
    spans = [
        GoldSpan(doc.doc_id, 1, 1),
        GoldSpan(doc.doc_id, 7, 10),
    ]
    ids = spans_to_chunk_ids(spans, chunks)
    assert len(ids) == 2


def test_span_with_wrong_doc_maps_to_nothing() -> None:
    doc = _doc()
    chunks = PerJobChunker().chunk(doc, parse_file(doc))
    assert span_to_chunk_ids(GoldSpan("other", 1, 2), chunks) == set()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
