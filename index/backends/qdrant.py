"""Qdrant backend stub.

The pilot must not require a vector database.  Selecting this backend raises at
construction time, before any query can be answered, so a configuration cannot
silently fall back to something else.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class QdrantBackend:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "QdrantBackend is a stub. The pilot uses NumpyVectorBackend; implement the "
            "VectorBackend protocol in index/backends/qdrant.py before selecting qdrant."
        )

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError

    def search(
        self, query: np.ndarray, k: int, allowed_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:  # pragma: no cover
        raise NotImplementedError

    def __len__(self) -> int:  # pragma: no cover
        return 0
