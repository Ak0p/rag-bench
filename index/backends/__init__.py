"""Vector backend selection."""

from __future__ import annotations

from index.backends.numpy import NumpyVectorBackend
from index.backends.qdrant import QdrantBackend

__all__ = ["NumpyVectorBackend", "QdrantBackend"]
