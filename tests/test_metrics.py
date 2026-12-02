from __future__ import annotations

import pytest

from eval.metrics import exact_match, f1_score, mrr, ndcg_at_k, recall_at_budget, recall_at_k


def test_recall_at_k_and_budget_differ() -> None:
    gold = {"a", "b", "c"}
    retrieved = ["x", "a", "y", "b", "c"]
    assert recall_at_k(retrieved, gold, 2) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, gold, 5) == pytest.approx(1.0)
    assert recall_at_budget(retrieved, gold) == pytest.approx(1.0)


def test_recall_rejects_empty_gold() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 5)


def test_mrr_and_ndcg() -> None:
    gold = {"a", "b"}
    assert mrr(["x", "a", "b"], gold) == pytest.approx(0.5)
    assert ndcg_at_k(["a", "b"], gold, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], gold, 10) == 0.0


def test_f1_ignores_cited_line() -> None:
    prediction = "Marek Dolny optical alignment certification\nCITED: chunk-1, chunk-2"
    gold = "Marek Dolny; the optical alignment certification."
    assert f1_score(prediction, gold) > 0.5
    assert f1_score("unrelated", gold) == 0.0


def test_exact_match_normalises_punctuation_and_case() -> None:
    assert (
        exact_match("Ten years; the Vela Horizon grant.", "ten years the vela horizon grant") == 1.0
    )
    assert exact_match("Ten years", "Eleven years") == 0.0
