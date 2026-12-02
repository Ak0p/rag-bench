from __future__ import annotations

from pathlib import Path

import pytest

from index.embedder import FixtureEmbedder
from server.mcp_server import MCPServer, ToolError, load_processed


@pytest.fixture()
def server(processed_root: Path) -> MCPServer:
    corpus = load_processed(processed_root / "fixture_ci", "fixture_ci")
    return MCPServer(
        corpus,
        chunker="per_job",
        retriever="vector",
        graph_variant="exact",
        embedder=FixtureEmbedder(),
        context_budget_tokens=400,
    )


def test_tool_definitions_have_the_exact_names(server: MCPServer) -> None:
    names = [definition["name"] for definition in server.tool_definitions()]
    assert names == ["search", "graph_search", "expand", "resolve", "fetch"]


def test_search_returns_chunk_citations_and_stats(server: MCPServer) -> None:
    result = server.call_tool("search", {"query": "npm install node", "k": 3})
    assert set(result) == {"citations", "context", "stats"}
    assert result["stats"]["tokens"] == 0
    assert result["stats"]["took_ms"] >= 0
    assert result["citations"]
    for citation in result["citations"]:
        assert set(citation) == {
            "chunk_id",
            "doc_id",
            "start_line",
            "end_line",
            "score",
        }
        assert citation["start_line"] <= citation["end_line"]
        assert citation["chunk_id"] in server.chunk_by_id


def test_search_filter_restricts_to_repo(server: MCPServer) -> None:
    repo = server.corpus.docs[server.chunks[0].doc_id].repo
    result = server.call_tool(
        "search",
        {"query": "npm install", "k": 5, "filter": {"repo": repo}},
    )
    assert all(server.corpus.docs[c["doc_id"]].repo == repo for c in result["citations"])


def test_graph_search_expand_resolve_and_fetch(server: MCPServer) -> None:
    graph = server.call_tool(
        "graph_search",
        {"query": "npm_install node_modules", "budget_tokens": 400, "k": 5},
    )
    assert set(graph) == {"citations", "nodes", "context", "stats"}
    assert graph["stats"]["hops_used"] == 1
    if graph["nodes"]:
        expanded = server.call_tool(
            "expand",
            {"node_ids": graph["nodes"][:2], "hops": 1, "budget_tokens": 400},
        )
        assert set(expanded) == {"citations", "nodes", "edges", "context", "stats"}
        for node in expanded["nodes"]:
            assert {"id", "kind", "name", "source", "meta"} == set(node)
        for edge in expanded["edges"]:
            assert {"src", "dst", "kind", "source", "meta"} == set(edge)

    resolved = server.call_tool("resolve", {"anchor": "npm_install", "kind": "job"})
    assert resolved["record"]["name"] == "npm_install"
    assert resolved["chain"][0]["node_id"] == resolved["record"]["id"]
    assert resolved["citations"]
    first_id = resolved["citations"][0]["chunk_id"]
    fetched = server.call_tool("fetch", {"citation_ids": [first_id]})
    assert fetched["documents"][0]["chunk_id"] == first_id
    assert fetched["documents"][0]["text"]


def test_fetch_unknown_id_fails_loudly(server: MCPServer) -> None:
    with pytest.raises(ToolError, match="unknown citation"):
        server.call_tool("fetch", {"citation_ids": ["does-not-exist"]})


def test_unknown_tool_fails_loudly(server: MCPServer) -> None:
    with pytest.raises(ToolError, match="unknown tool"):
        server.call_tool("nope", {})


def test_graph_search_links_an_explicit_job_name_to_its_node(server: MCPServer) -> None:
    result = server.call_tool(
        "graph_search",
        {
            "query": "Which job must finish before container_dive starts?",
            "budget_tokens": 400,
            "k": 5,
        },
    )
    assert any(node.endswith(":container_dive") for node in result["nodes"])
