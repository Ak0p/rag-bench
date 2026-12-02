"""Embedding clients.  No torch, no local model weights in the harness process."""

from __future__ import annotations

import hashlib
import json
import math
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
    without a TEI/Ollama server, and it is stable across processes (blake2b, not
    Python's salted ``hash``).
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
    provider: str  # tei | ollama
    url: str
    model: str
    revision: str = ""
    timeout_s: float = 60.0
    batch_size: int = 32


class HttpEmbedder:
    """TEI or Ollama embedding client.

    The model name and revision are part of the config.  The revision is sent
    as part of the model identifier so a server-side alias cannot silently
    change the vectors between runs.
    """

    def __init__(self, config: HttpEmbedderConfig) -> None:
        if config.provider not in {"tei", "ollama"}:
            raise EmbeddingError(f"unknown embedding provider {config.provider!r}")
        self.config = config
        self.model = f"{config.model}@{config.revision}" if config.revision else config.model
        self.dimension = 0
        self._tokens = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension or 0), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            batches.append(self._embed_batch(batch))
            self._tokens += sum(count_tokens(text) for text in batch)
        matrix = np.vstack(batches).astype(np.float32)
        if self.dimension == 0:
            self.dimension = int(matrix.shape[1])
        elif matrix.shape[1] != self.dimension:
            raise EmbeddingError(
                f"embedding dimension changed: {matrix.shape[1]} != {self.dimension}"
            )
        return matrix

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        if self.config.provider == "tei":
            url = self.config.url.rstrip("/") + "/embed"
            payload: dict[str, Any] = {"inputs": texts, "model": self.model}
        else:
            url = self.config.url.rstrip("/") + "/api/embed"
            payload = {"model": self.model, "input": texts}
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise EmbeddingError(f"{self.config.provider} embedding request failed: {exc}") from exc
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
        return matrix

    def tokens_used(self) -> int:
        return self._tokens


def embedder_from_config(config: dict[str, Any]) -> Embedder:
    kind = config.get("kind", "fixture")
    if kind == "fixture":
        return FixtureEmbedder(dimension=int(config.get("dimension", 256)))
    if kind == "http":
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
    raise EmbeddingError(f"unknown embedder kind {kind!r}; expected fixture or http")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if math.isclose(denominator, 0.0):
        return 0.0
    return float(np.dot(a, b) / denominator)
