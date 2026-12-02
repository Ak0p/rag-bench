"""Flat dense index over chunks, backed by the VectorBackend interface."""

from __future__ import annotations

from collections.abc import Iterable

from contracts.schemas import Chunk, Citation
from index.backends.numpy import NumpyVectorBackend
from index.embedder import Embedder, l2_normalize


class FlatIndex:
    def __init__(
        self,
        chunks: Iterable[Chunk],
        embedder: Embedder,
        backend: NumpyVectorBackend | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        if len(self.chunk_by_id) != len(self.chunks):
            raise ValueError("duplicate chunk_id in flat corpus")
        self.embedder = embedder
        self.backend = backend or NumpyVectorBackend()
        self._index_cost_tokens = 0
        if self.chunks:
            before = embedder.tokens_used()
            vectors = l2_normalize(embedder.embed([chunk.text for chunk in self.chunks]))
            self._index_cost_tokens = embedder.tokens_used() - before
            self.backend.add([chunk.chunk_id for chunk in self.chunks], vectors)

    @property
    def index_cost_tokens(self) -> int:
        return self._index_cost_tokens

    def search(
        self, query: str, k: int = 10, allowed_ids: set[str] | None = None
    ) -> list[Citation]:
        if not self.chunks:
            return []
        query_vector = l2_normalize(self.embedder.embed([query]))[0]
        hits = self.backend.search(query_vector, k, allowed_ids)
        citations: list[Citation] = []
        for chunk_id, score in hits:
            chunk = self.chunk_by_id[chunk_id]
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    score=float(score),
                )
            )
        return citations

    def citations_for(self, chunk_ids: Iterable[str], score: float = 0.0) -> list[Citation]:
        citations = []
        for chunk_id in chunk_ids:
            chunk = self.chunk_by_id.get(chunk_id)
            if chunk is not None:
                citations.append(
                    Citation(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        score=score,
                    )
                )
        return citations
