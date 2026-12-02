from __future__ import annotations

import sys
from pathlib import Path

from server.tools import StdioMCPClient


def test_stdio_client_speaks_mcp_and_calls_search(pilot_config, built, repo_root: Path) -> None:
    config_path, _config = pilot_config
    command = [
        sys.executable,
        "-m",
        "server.mcp_server",
        "--config",
        str(config_path),
        "--corpus",
        "fixture_ci",
        "--chunker",
        "per_job",
        "--retriever",
        "vector",
        "--graph-variant",
        "exact",
        "--stdio",
    ]
    client = StdioMCPClient(command, cwd=str(repo_root))
    try:
        assert client.available_tools == {
            "search",
            "graph_search",
            "expand",
            "resolve",
            "fetch",
        }
        result = client.call_tool("search", {"query": "npm install node", "k": 2})
        assert result["citations"]
        assert "stats" in result
    finally:
        client.close()
