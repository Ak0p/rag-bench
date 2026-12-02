"""BM25, implemented directly so the baseline is inspectable.

The index is built from the same chunk objects as the vector index, which keeps
citations in one ID space.  No rank_bm25 dependency; the formula is the usual
Okapi BM25 with k1=1.5, b=0.75.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from contracts.schemas import Chunk, Citation
from contracts.tokens import tokenize


class BM25Index:
    def __init__(self, chunks: Iterable[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        if len(self.chunk_by_id) != len(self.chunks):
            raise ValueError("duplicate chunk_id in BM25 corpus")
        self.term_frequencies: list[Counter[str]] = []
        self.lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self.term_frequencies.append(counts)
            self.lengths.append(len(tokens))
            document_frequency.update(counts.keys())
        self.n_docs = len(self.chunks)
        self.avg_length = sum(self.lengths) / self.n_docs if self.n_docs else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def search(
        self, query: str, k: int = 10, allowed_ids: set[str] | None = None
    ) -> list[Citation]:
        if k < 1:
            raise ValueError("k must be >= 1")
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scores: list[tuple[float, Chunk]] = []
        for position, chunk in enumerate(self.chunks):
            if allowed_ids is not None and chunk.chunk_id not in allowed_ids:
                continue
            length = self.lengths[position]
            counts = self.term_frequencies[position]
            score = 0.0
            for term in terms:
                frequency = counts.get(term)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * (length / (self.avg_length or 1.0))
                )
                score += self.idf.get(term, 0.0) * (frequency * (self.k1 + 1.0) / denominator)
            if score > 0:
                scores.append((score, chunk))
        scores.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            Citation(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                score=float(score),
            )
            for score, chunk in scores[:k]
        ]
