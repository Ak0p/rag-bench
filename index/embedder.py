"""Embedding clients.  No torch, no local model weights in the harness process."""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from contracts.tokens import count_tokens


class EmbeddingError(RuntimeError):
    """An embedding backend failed; never silently return zeros."""


class Embedder(Protocol):
    model: str
    dimension: int

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def tokens_used(self) -> int: ...


class FixtureEmbedder:
    """Deterministic feature-hashing embedder for offline tests and the pilot.

    This is a fixture, not a semantic model.  It makes the plumbing runnable
    without a TEI/Ollama/OpenAI server, and it is stable across processes
    (blake2b, not Python's salted ``hash``).
    """

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self.dimension = dimension
        self.model = "fixture-feature-hash-v1"
        self._tokens = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = count_tokens(text)
            self._tokens += tokens
            for token in _words(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                index = value % self.dimension
                sign = 1.0 if (value >> 63) & 1 else -1.0
                matrix[row, index] += sign
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix

    def tokens_used(self) -> int:
        return self._tokens


def _words(text: str) -> list[str]:
    import re

    return re.findall(r"[A-Za-z0-9_]+", text.lower())


@dataclass(frozen=True)
class HttpEmbedderConfig:
    provider: str  # tei | ollama | openai
    url: str
    model: str
    revision: str = ""
    api_key: str | None = None
    organization: str | None = None
    dimensions: int | None = None
    encoding_format: str = "float"
    timeout_s: float = 60.0
    batch_size: int = 32


class HttpEmbedder:
    """TEI, Ollama or OpenAI embedding client.

    TEI/Ollama are self-hosted and do not report token usage; their token count
    is the harness's documented local estimate.  OpenAI reports usage, and that
    value is used directly so index cost is not an estimate.
    """

    def __init__(self, config: HttpEmbedderConfig) -> None:
        if config.provider not in {"tei", "ollama", "openai"}:
            raise EmbeddingError(f"unknown embedding provider {config.provider!r}")
        if config.dimensions is not None and config.dimensions < 1:
            raise EmbeddingError("dimensions must be >= 1")
        self.config = config
        self.revision = config.revision
        if config.provider == "openai":
            # OpenAI model IDs are exact; appending a revision would make the
            # request invalid.  The revision is still recorded in the config
            # and run manifest.
            self.model = config.model
            self.api_key = config.api_key or os.environ.get("OPENAI_API_KEY", "")
            if not self.api_key:
                raise EmbeddingError("OpenAI embedder requires api_key in config or OPENAI_API_KEY")
        else:
            self.model = f"{config.model}@{config.revision}" if config.revision else config.model
            self.api_key = None
        self.dimension = 0
        self._tokens = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension or 0), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            matrix, reported_tokens = self._embed_batch(batch)
            batches.append(matrix)
            if reported_tokens is None:
                self._tokens += sum(count_tokens(text) for text in batch)
            else:
                self._tokens += reported_tokens
        matrix = np.vstack(batches).astype(np.float32)
        if self.dimension == 0:
            self.dimension = int(matrix.shape[1])
        elif matrix.shape[1] != self.dimension:
            raise EmbeddingError(
                f"embedding dimension changed: {matrix.shape[1]} != {self.dimension}"
            )
        return matrix

    def _endpoint(self) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.config.provider == "openai":
            base = self.config.url.rstrip("/")
            url = base if base.endswith("/embeddings") else base + "/embeddings"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            if self.config.organization:
                headers["OpenAI-Organization"] = self.config.organization
            payload: dict[str, Any] = {"model": self.model, "input": []}
            if self.config.dimensions is not None:
                payload["dimensions"] = self.config.dimensions
            if self.config.encoding_format:
                payload["encoding_format"] = self.config.encoding_format
            return url, headers, payload
        if self.config.provider == "tei":
            return (
                self.config.url.rstrip("/") + "/embed",
                {"Content-Type": "application/json"},
                {"inputs": [], "model": self.model},
            )
        return (
            self.config.url.rstrip("/") + "/api/embed",
            {"Content-Type": "application/json"},
            {"model": self.model, "input": []},
        )

    def _embed_batch(self, texts: list[str]) -> tuple[np.ndarray, int | None]:
        url, headers, payload = self._endpoint()
        payload["input" if self.config.provider != "tei" else "inputs"] = texts
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise EmbeddingError(f"{self.config.provider} embedding request failed: {exc}") from exc

        reported_tokens: int | None = None
        if self.config.provider == "openai":
            if not isinstance(data, dict):
                raise EmbeddingError("OpenAI embedding response must be a JSON object")
            raw_vectors = data.get("data")
            if not isinstance(raw_vectors, list) or not raw_vectors:
                raise EmbeddingError(f"unexpected OpenAI response keys: {sorted(data)}")
            indexed = []
            for position, item in enumerate(raw_vectors):
                if not isinstance(item, dict) or "embedding" not in item:
                    raise EmbeddingError("OpenAI response item is missing embedding")
                indexed.append((int(item.get("index", position)), item["embedding"]))
            indexed.sort(key=lambda pair: pair[0])
            vectors = [embedding for _index, embedding in indexed]
            usage = data.get("usage")
            if not isinstance(usage, dict) or "prompt_tokens" not in usage:
                raise EmbeddingError(
                    "OpenAI response is missing usage.prompt_tokens; refusing to estimate"
                )
            reported_tokens = int(usage["prompt_tokens"])
        else:
            if isinstance(data, list):
                # TEI's /embed returns a bare JSON array of vectors.
                vectors = data
            else:
                vectors = data.get("embeddings")
                if vectors is None:
                    vectors = data.get("data")
            if vectors is None:
                raise EmbeddingError(f"unexpected embedding response keys: {sorted(data)}")
            if vectors and isinstance(vectors[0], dict):
                vectors = [item["embedding"] for item in vectors]

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise EmbeddingError(
                f"embedding shape {matrix.shape} does not match {len(texts)} inputs"
            )
        return matrix, reported_tokens

    def tokens_used(self) -> int:
        return self._tokens


class OpenAIEmbedder(HttpEmbedder):
    """Explicit OpenAI embeddings client.

    The API key comes from the constructor or ``OPENAI_API_KEY``.  Token usage
    is taken from the response's ``usage.prompt_tokens``; a missing usage object
    raises instead of falling back to a local estimate.
    """

    def __init__(
        self,
        model: str,
        *,
        url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        organization: str | None = None,
        dimensions: int | None = None,
        encoding_format: str = "float",
        timeout_s: float = 60.0,
        batch_size: int = 32,
        revision: str = "",
    ) -> None:
        super().__init__(
            HttpEmbedderConfig(
                provider="openai",
                url=url,
                model=model,
                revision=revision,
                api_key=api_key,
                organization=organization,
                dimensions=dimensions,
                encoding_format=encoding_format,
                timeout_s=timeout_s,
                batch_size=batch_size,
            )
        )


def _openai_embedder_from_config(config: dict[str, Any]) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        model=config["model"],
        url=config.get("url", "https://api.openai.com/v1"),
        api_key=config.get("api_key"),
        organization=config.get("organization"),
        dimensions=int(config["dimensions"]) if config.get("dimensions") is not None else None,
        encoding_format=str(config.get("encoding_format", "float")),
        timeout_s=float(config.get("timeout_s", 60.0)),
        batch_size=int(config.get("batch_size", 32)),
        revision=str(config.get("revision", "")),
    )


def embedder_from_config(config: dict[str, Any]) -> Embedder:
    kind = config.get("kind", "fixture")
    if kind == "fixture":
        return FixtureEmbedder(dimension=int(config.get("dimension", 256)))
    if kind == "openai":
        return _openai_embedder_from_config(config)
    if kind == "http":
        if config["provider"] == "openai":
            return _openai_embedder_from_config(config)
        return HttpEmbedder(
            HttpEmbedderConfig(
                provider=config["provider"],
                url=config["url"],
                model=config["model"],
                revision=config.get("revision", ""),
                timeout_s=float(config.get("timeout_s", 60.0)),
                batch_size=int(config.get("batch_size", 32)),
            )
        )
    raise EmbeddingError(f"unknown embedder kind {kind!r}; expected fixture, http or openai")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if math.isclose(denominator, 0.0):
        return 0.0
    return float(np.dot(a, b) / denominator)
