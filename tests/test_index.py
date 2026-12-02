from __future__ import annotations

import numpy as np
import pytest

from contracts.schemas import Chunk
from index.backends.numpy import NumpyVectorBackend
from index.backends.qdrant import QdrantBackend
from index.bm25 import BM25Index


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc",
        start_line=1,
        end_line=2,
        text=text,
        meta={"chunker": "test", "n_tokens": len(text.split())},
    )


def test_bm25_ranks_lexical_match_first() -> None:
    index = BM25Index(
        [
            _chunk("c1", "docker build and push an image"),
            _chunk("c2", "node npm install and run the linters"),
            _chunk("c3", "deploy the container to production"),
        ]
    )
    hits = index.search("npm install node", k=3)
    assert hits[0].chunk_id == "c2"
    assert hits[0].score > 0


def test_bm25_respects_allowed_ids() -> None:
    index = BM25Index([_chunk("c1", "alpha beta"), _chunk("c2", "alpha gamma")])
    hits = index.search("alpha", k=2, allowed_ids={"c2"})
    assert [hit.chunk_id for hit in hits] == ["c2"]


def test_numpy_backend_returns_cosine_order() -> None:
    backend = NumpyVectorBackend()
    backend.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    hits = backend.search(np.array([1.0, 0.0], dtype=np.float32), k=2)
    assert hits[0][0] == "a"
    assert hits[0][1] > hits[1][1]


def test_qdrant_stub_fails_loudly() -> None:
    with pytest.raises(NotImplementedError, match="stub"):
        QdrantBackend()
