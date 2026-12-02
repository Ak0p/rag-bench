"""Retrieval and answer metrics.

Gold evidence is a set of chunk IDs obtained by mapping source spans through
``contracts.span_to_chunk`` for the chunker under test.  The metric functions
never see the retriever; they only see ranked chunk IDs and the gold set.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

from contracts.tokens import tokenize


def _unique(ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for identifier in ids:
        if identifier not in seen:
            seen.add(identifier)
            ordered.append(identifier)
    return ordered


def recall_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        raise ValueError("gold set must be non-empty")
    if k < 1:
        raise ValueError("k must be >= 1")
    hits = set(_unique(retrieved)[:k]) & gold
    return len(hits) / len(gold)


def recall_at_budget(retrieved: Iterable[str], gold: set[str]) -> float:
    if not gold:
        raise ValueError("gold set must be non-empty")
    hits = set(_unique(retrieved)) & gold
    return len(hits) / len(gold)


def mrr(retrieved: Sequence[str], gold: set[str]) -> float:
    for rank, identifier in enumerate(_unique(retrieved), start=1):
        if identifier in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: set[str], k: int = 10) -> float:
    if not gold:
        raise ValueError("gold set must be non-empty")
    if k < 1:
        raise ValueError("k must be >= 1")
    ranked = _unique(retrieved)[:k]
    dcg = 0.0
    for rank, identifier in enumerate(ranked, start=1):
        if identifier in gold:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def _answer_text(answer: str) -> str:
    return re.sub(r"CITED:.*$", "", answer, flags=re.IGNORECASE | re.MULTILINE).strip()


def f1_score(prediction: str, gold: str) -> float:
    predicted = tokenize(_answer_text(prediction))
    expected = tokenize(gold)
    if not predicted or not expected:
        return 0.0
    predicted_counts = Counter(predicted)
    expected_counts = Counter(expected)
    overlap = sum((predicted_counts & expected_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def normalise_answer(text: str) -> str:
    text = _answer_text(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if normalise_answer(prediction) == normalise_answer(gold) else 0.0


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
