"""Span -> chunk mapping.  Gold evidence never uses chunk IDs directly."""

from __future__ import annotations

from collections.abc import Iterable

from contracts.schemas import Chunk, GoldSpan


def span_overlaps_chunk(span: GoldSpan, chunk: Chunk, min_overlap: int = 1) -> bool:
    if span.doc_id != chunk.doc_id:
        return False
    overlap = min(span.end_line, chunk.end_line) - max(span.start_line, chunk.start_line) + 1
    return overlap >= min_overlap


def chunks_for_span(span: GoldSpan, chunks: Iterable[Chunk], min_overlap: int = 1) -> list[Chunk]:
    if span.start_line > span.end_line:
        raise ValueError(f"invalid span {span}: start_line > end_line")
    return [c for c in chunks if span_overlaps_chunk(span, c, min_overlap)]


def span_to_chunk_ids(span: GoldSpan, chunks: Iterable[Chunk], min_overlap: int = 1) -> set[str]:
    return {c.chunk_id for c in chunks_for_span(span, chunks, min_overlap)}


def spans_to_chunk_ids(
    spans: Iterable[GoldSpan], chunks: Iterable[Chunk], min_overlap: int = 1
) -> set[str]:
    chunk_list = list(chunks)
    ids: set[str] = set()
    for span in spans:
        ids.update(span_to_chunk_ids(span, chunk_list, min_overlap))
    return ids


def chunk_id_to_chunk(chunks: Iterable[Chunk]) -> dict[str, Chunk]:
    return {c.chunk_id: c for c in chunks}
