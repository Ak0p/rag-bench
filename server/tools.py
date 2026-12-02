"""Tool surfaces: the only thing an arm is allowed to know about retrieval.

``LocalToolSurface`` is the in-process mock used by ``make pilot``.
``StdioMCPClient`` is the real boundary: a subprocess speaking MCP JSON-RPC.
There is no import of an index into the agent loop.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from typing import Any, ClassVar, Protocol

from server.mcp_server import MCPServer, ToolError


class ToolSurface(Protocol):
    available_tools: set[str]

    def tool_schemas(self) -> list[dict[str, Any]]: ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


class LocalToolSurface:
    def __init__(self, server: MCPServer, tools: Iterable[str]) -> None:
        self.server = server
        self.available_tools = set(tools)
        unknown = self.available_tools - {"search", "graph_search", "expand", "resolve", "fetch"}
        if unknown:
            raise ToolError(f"unknown tools requested: {sorted(unknown)}")

    def tool_schemas(self) -> list[dict[str, Any]]:
        return self.server.tool_schemas_for_llm(sorted(self.available_tools))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self.available_tools:
            raise ToolError(
                f"tool {name!r} is not on this arm's surface; available={sorted(self.available_tools)}"
            )
        return self.server.call_tool(name, arguments)

    def node_names(self) -> list[str]:
        return sorted({node.name for node in self.server.nodes if node.name})


class StdioMCPClient:
    """MCP client over stdio.  Production servers must satisfy the same tools."""

    def __init__(self, command: list[str], *, cwd: str | None = None) -> None:
        self.command = command
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        self._next_id = 1
        self._initialize()

    def _send(self, payload: dict[str, Any]) -> None:
        if self.process.stdin is None:
            raise ToolError("MCP process has no stdin")
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()

    def _read_response(self, request_id: int) -> dict[str, Any]:
        if self.process.stdout is None:
            raise ToolError("MCP process has no stdout")
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise ToolError("MCP server exited before responding")
            payload = json.loads(line)
            if payload.get("id") == request_id:
                if "error" in payload:
                    raise ToolError(f"MCP error: {payload['error']}")
                return payload["result"]
            # Server-initiated notifications are ignored by this thin client.

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id = self._next_id
        self._next_id += 1
        self._send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params or {},
            }
        )
        return self._read_response(request_id)

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "ir-bench-harness", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        tools = self._request("tools/list", {})["tools"]
        self.available_tools = {tool["name"] for tool in tools}
        self._definitions = tools

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("inputSchema", {"type": "object"}),
            }
            for tool in self._definitions
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            text = result.get("content", [{}])[0].get("text", "MCP tool error")
            raise ToolError(text)
        if "structuredContent" in result:
            return result["structuredContent"]
        text = result["content"][0]["text"]
        return json.loads(text)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.process.kill()

    def __enter__(self) -> StdioMCPClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AzureSearchToolSurface:
    """Stub for the production Azure AI Search MCP server.

    The pilot must not depend on it.  Selecting it fails before any query is
    answered, and the error names the contract it must implement.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "AzureSearchToolSurface is a stub. Implement the five tools from "
            "CONTRACTS.md against the production MCP server; do not put Azure in "
            "the pilot path."
        )

    available_tools: ClassVar[set[str]] = set()

    def tool_schemas(self) -> list[dict[str, Any]]:  # pragma: no cover
        raise NotImplementedError

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError
