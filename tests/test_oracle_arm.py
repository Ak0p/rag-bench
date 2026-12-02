from __future__ import annotations

from pathlib import Path

from arms.loop import ArmRun
from contracts.schemas import Citation
from contracts.span_to_chunk import spans_to_chunk_ids
from eval.metrics import (
    exact_match,
    f1_score,
    mrr,
    ndcg_at_k,
    recall_at_budget,
    recall_at_k,
)
from server.mcp_server import load_processed


def test_oracle_arm_scores_one(processed_root: Path) -> None:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    chunks = corpus.chunks_by_chunker["per_job"]
    query = corpus.queries["ci02"]
    gold = spans_to_chunk_ids(query.gold_spans, chunks)
    assert gold
    citations = []
    for chunk in chunks:
        if chunk.chunk_id in gold:
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    score=1.0,
                )
            )
    run = ArmRun(
        qid=query.qid,
        answer=query.answer,
        citations_union=citations,
        cited_chunk_ids=[citation.chunk_id for citation in citations],
    )
    retrieved = [citation.chunk_id for citation in run.citations_union]
    assert recall_at_k(retrieved, gold, 5) == 1.0
    assert recall_at_budget(retrieved, gold) == 1.0
    assert recall_at_budget(run.cited_chunk_ids, gold) == 1.0
    assert mrr(retrieved, gold) == 1.0
    assert ndcg_at_k(retrieved, gold, 10) == 1.0
    assert f1_score(query.answer, query.answer) == 1.0
    assert exact_match(query.answer, query.answer) == 1.0


def test_oracle_with_partial_citations_is_not_one(processed_root: Path) -> None:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    chunks = corpus.chunks_by_chunker["per_job"]
    query = corpus.queries["ci02"]
    gold = spans_to_chunk_ids(query.gold_spans, chunks)
    assert len(gold) > 1
    partial = sorted(gold)[:1]
    assert 0.0 < recall_at_budget(partial, gold) < 1.0
