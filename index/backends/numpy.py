"""Vector backend interface.

The pilot uses ``NumpyVectorBackend``.  ``QdrantBackend`` exists only to make
the swap point explicit and to fail loudly if a config selects it before the
implementation is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class VectorBackend(Protocol):
    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    def search(
        self, query: np.ndarray, k: int, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]: ...

    def __len__(self) -> int: ...


class NumpyVectorBackend:
    """Brute-force cosine search.  Adequate below ~10^5 chunks."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.index: dict[str, int] = {}
        self.vectors: np.ndarray | None = None

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        if len(ids) != vectors.shape[0]:
            raise ValueError(f"ids/vectors mismatch: {len(ids)} != {vectors.shape[0]}")
        if self.vectors is None:
            self.vectors = vectors.astype(np.float32, copy=True)
        else:
            if vectors.shape[1] != self.vectors.shape[1]:
                raise ValueError(
                    f"dimension mismatch: {vectors.shape[1]} != {self.vectors.shape[1]}"
                )
            self.vectors = np.vstack([self.vectors, vectors.astype(np.float32, copy=True)])
        for _offset, identifier in enumerate(ids):
            if identifier in self.index:
                raise ValueError(f"duplicate vector id {identifier!r}")
            self.index[identifier] = len(self.ids)
            self.ids.append(identifier)

    def search(
        self, query: np.ndarray, k: int, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if self.vectors is None or not self.ids:
            return []
        query = query.reshape(-1).astype(np.float32)
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"query dimension {query.shape[0]} != index dimension {self.vectors.shape[1]}"
            )
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0:
            return []
        scores = self.vectors @ (query / query_norm)
        if allowed_ids is not None:
            mask = np.full(scores.shape[0], -np.inf, dtype=np.float32)
            for identifier in allowed_ids:
                position = self.index.get(identifier)
                if position is not None:
                    mask[position] = 0.0
            scores = scores + mask
        top_positions = np.argsort(-scores)[:k]
        return [
            (self.ids[position], float(scores[position]))
            for position in top_positions
            if np.isfinite(scores[position])
        ]

    def __len__(self) -> int:
        return len(self.ids)
