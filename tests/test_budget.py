from __future__ import annotations

from pathlib import Path

import pytest

from arms.loop import AgentLoop
from index.embedder import FixtureEmbedder
from server.mcp_server import MCPServer, load_processed
from server.mocks import ScriptedLLM
from server.tools import LocalToolSurface


@pytest.mark.parametrize(
    ("tools", "budget"),
    [
        (["search", "fetch"], 1),
        (["search", "fetch"], 5),
        (["graph_search", "expand", "fetch"], 1),
        (["graph_search", "expand", "fetch"], 5),
    ],
)
def test_agent_loop_never_exceeds_budget(
    processed_root: Path, tools: list[str], budget: int
) -> None:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    server = MCPServer(
        corpus,
        chunker="per_job",
        retriever="vector",
        graph_variant="exact",
        embedder=FixtureEmbedder(),
    )
    surface = LocalToolSurface(server, tools)
    loop = AgentLoop(
        surface,
        ScriptedLLM(),
        max_tool_calls=budget,
        context_budget_tokens=400,
        seed=0,
    )
    query = corpus.queries["ci03"]
    run = loop.run(query.qid, query.question)
    assert run.tool_calls <= budget
    assert len(run.trace) == run.tool_calls
    assert run.stop_reason in {"final", "budget_exhausted", "max_tool_calls", "error"}
    assert all(citation.chunk_id for citation in run.citations_union)


def test_budget_one_forces_a_single_flat_call(processed_root: Path) -> None:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    server = MCPServer(
        corpus,
        chunker="per_job",
        retriever="vector",
        graph_variant="exact",
        embedder=FixtureEmbedder(),
    )
    surface = LocalToolSurface(server, ["search", "fetch"])
    run = AgentLoop(surface, ScriptedLLM(), max_tool_calls=1).run(
        "ci01", corpus.queries["ci01"].question
    )
    assert run.tool_calls == 1
    assert run.stop_reason == "budget_exhausted"


def test_server_side_tokens_are_added_to_the_row(processed_root: Path) -> None:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    server = MCPServer(
        corpus,
        chunker="per_job",
        retriever="vector",
        graph_variant="exact",
        embedder=FixtureEmbedder(),
    )
    surface = LocalToolSurface(server, ["search", "fetch"])
    run = AgentLoop(surface, ScriptedLLM(), max_tool_calls=1).run(
        "ci01", corpus.queries["ci01"].question
    )
    assert run.server_tokens == sum(item["tokens"] for item in run.trace)


def test_result_row_tool_calls_match_the_arm_budget(pilot_config, processed_root: Path) -> None:
    import copy

    from eval.harness import _arm_configs, run_corpus

    _config_path, base = pilot_config
    config = copy.deepcopy(base)
    config["corpora"]["fixture_ci"]["chunkers"] = ["per_job"]
    config["per_corpus_arms"] = {"fixture_ci": ["b", "d"]}
    rows = run_corpus(
        "fixture_ci",
        config,
        processed_root=processed_root,
        arms=_arm_configs(config),
        seeds=[0],
    )
    assert rows
    budgets = {"b": 5, "d": 5}
    for row in rows:
        assert row["tool_calls"] <= budgets[row["arm"]]
