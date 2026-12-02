from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from index.embedder import (
    EmbeddingError,
    HttpEmbedder,
    HttpEmbedderConfig,
    embedder_from_config,
)


class _FakeResponse:
    def __init__(self, payload: Any) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


def _openai_payload() -> dict[str, Any]:
    return {
        "data": [
            {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
        ],
        "usage": {"prompt_tokens": 17, "total_tokens": 17},
    }


def test_openai_embedder_uses_endpoint_headers_and_usage(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return _FakeResponse(_openai_payload())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    embedder = HttpEmbedder(
        HttpEmbedderConfig(
            provider="openai",
            model="text-embedding-3-small",
            url="https://api.openai.com/v1",
            api_key="sk-test",
            dimensions=2,
        )
    )
    matrix = embedder.embed(["alpha", "beta"])
    assert matrix.shape == (2, 2)
    assert np.allclose(matrix, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert embedder.dimension == 2
    assert embedder.tokens_used() == 17
    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    assert captured["body"]["model"] == "text-embedding-3-small"
    assert captured["body"]["dimensions"] == 2
    assert captured["body"]["input"] == ["alpha", "beta"]
    assert captured["timeout"] == 60.0


def test_openai_embedder_refuses_to_estimate_missing_usage(monkeypatch) -> None:
    def fake_urlopen(request: Any, timeout: float):
        return _FakeResponse({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    embedder = HttpEmbedder(
        HttpEmbedderConfig(
            provider="openai",
            model="text-embedding-3-small",
            url="https://api.openai.com/v1",
            api_key="sk-test",
        )
    )
    with pytest.raises(EmbeddingError, match=r"usage\.prompt_tokens"):
        embedder.embed(["alpha"])


def test_openai_embedder_requires_a_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        HttpEmbedder(
            HttpEmbedderConfig(
                provider="openai",
                model="text-embedding-3-small",
                url="https://api.openai.com/v1",
                api_key=None,
            )
        )


def test_openai_factory_accepts_kind_or_provider(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    by_kind = embedder_from_config(
        {
            "kind": "openai",
            "model": "text-embedding-3-small",
            "url": "https://api.openai.com/v1",
            "dimensions": 2,
        }
    )
    by_provider = embedder_from_config(
        {
            "kind": "http",
            "provider": "openai",
            "model": "text-embedding-3-small",
            "url": "https://api.openai.com/v1",
        }
    )
    assert isinstance(by_kind, HttpEmbedder)
    assert isinstance(by_provider, HttpEmbedder)


def test_tei_response_shape_still_works(monkeypatch) -> None:
    def fake_urlopen(request: Any, timeout: float):
        return _FakeResponse([[1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    embedder = HttpEmbedder(
        HttpEmbedderConfig(provider="tei", url="http://127.0.0.1:8080", model="bge-m3")
    )
    matrix = embedder.embed(["alpha beta", "gamma"])
    assert matrix.shape == (2, 2)
    assert embedder.tokens_used() > 0
