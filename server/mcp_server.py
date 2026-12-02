"""Local reference MCP server and the exact tool contract.

The server is deliberately a thin wrapper over the processed artefacts.  It has
no agent loop and no hidden retries: a tool either returns citations or raises.
``stats.tokens`` is where a server-side LLM cost must be reported; the pilot
server's exact tools spend zero tokens, and the field is still present.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contracts.schemas import (
    Chunk,
    Citation,
    Document,
    Edge,
    GoldSpan,
    Node,
    Query,
    read_chunks,
    read_documents,
    read_queries,
)
from contracts.span_to_chunk import chunk_id_to_chunk, chunks_for_span
from contracts.tokens import count_tokens
from corpus.build import load_config
from index.bm25 import BM25Index
from index.embedder import Embedder, embedder_from_config
from index.flat import FlatIndex

TOOL_NAMES = ("search", "graph_search", "expand", "resolve", "fetch")
RESOLVE_KINDS = ("job", "include", "template", "variable")


class ToolError(RuntimeError):
    """A tool call was invalid or referenced missing data."""


@dataclass
class ProcessedCorpus:
    name: str
    kind: str
    docs: dict[str, Document]
    chunks_by_chunker: dict[str, list[Chunk]]
    queries: dict[str, Query]
    graphs: dict[str, tuple[list[Node], list[Edge]]]
    dataset: dict[str, Any]


def load_processed(corpus_dir: Path, name: str | None = None) -> ProcessedCorpus:
    docs = read_documents(corpus_dir / "docs.jsonl")
    doc_map = {doc.doc_id: doc for doc in docs}
    chunks_by_chunker: dict[str, list[Chunk]] = {}
    for path in sorted(corpus_dir.glob("chunks_*.jsonl")):
        chunker = path.stem.removeprefix("chunks_")
        chunks_by_chunker[chunker] = read_chunks(path)
    if not chunks_by_chunker:
        raise ToolError(f"{corpus_dir}: no chunks_*.jsonl files")
    queries = {query.qid: query for query in read_queries(corpus_dir / "queries.jsonl")}
    graphs: dict[str, tuple[list[Node], list[Edge]]] = {}
    for path in sorted(corpus_dir.glob("graph_*.json")):
        variant = path.stem.removeprefix("graph_")
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = [Node(**row) for row in data["nodes"]]
        edges = [Edge(**row) for row in data["edges"]]
        graphs[variant] = (nodes, edges)
    if not graphs:
        raise ToolError(f"{corpus_dir}: no graph_*.json files")
    dataset_path = corpus_dir / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8")) if dataset_path.exists() else {}
    return ProcessedCorpus(
        name=name or corpus_dir.name,
        kind=dataset.get("kind", "unknown"),
        docs=doc_map,
        chunks_by_chunker=chunks_by_chunker,
        queries=queries,
        graphs=graphs,
        dataset=dataset,
    )


class MCPServer:
    """Reference implementation of the five tools described in CONTRACTS.md."""

    def __init__(
        self,
        corpus: ProcessedCorpus,
        *,
        chunker: str,
        retriever: str,
        graph_variant: str,
        embedder: Embedder,
        context_budget_tokens: int = 1200,
    ) -> None:
        if chunker not in corpus.chunks_by_chunker:
            raise ToolError(
                f"{corpus.name}: chunker {chunker!r} not processed; "
                f"available={sorted(corpus.chunks_by_chunker)}"
            )
        if graph_variant not in corpus.graphs:
            raise ToolError(
                f"{corpus.name}: graph variant {graph_variant!r} not processed; "
                f"available={sorted(corpus.graphs)}"
            )
        if retriever not in {"vector", "lexical"}:
            raise ToolError(f"unknown retriever {retriever!r}")
        self.corpus = corpus
        self.chunker = chunker
        self.retriever = retriever
        self.graph_variant = graph_variant
        self.embedder = embedder
        self.context_budget_tokens = context_budget_tokens
        self.chunks = corpus.chunks_by_chunker[chunker]
        self.chunk_by_id = chunk_id_to_chunk(self.chunks)
        self.nodes, self.edges = corpus.graphs[graph_variant]
        self.node_by_id = {node.id: node for node in self.nodes}
        self.edge_by_nodes: dict[str, list[Edge]] = {}
        for edge in self.edges:
            self.edge_by_nodes.setdefault(edge.src, []).append(edge)
            self.edge_by_nodes.setdefault(edge.dst, []).append(edge)
        self.flat = FlatIndex(self.chunks, embedder) if retriever == "vector" else None
        self.lexical = BM25Index(self.chunks) if retriever == "lexical" else None
        self.seed_index = self.flat or FlatIndex(self.chunks, embedder)
        self._server_tokens = 0

    # ------------------------------------------------------------------ filtering
    def _allowed_ids(self, filter_spec: dict[str, Any] | None) -> set[str] | None:
        if not filter_spec:
            return None
        repo = filter_spec.get("repo")
        path = filter_spec.get("path")
        kind = filter_spec.get("kind")
        allowed: set[str] = set()
        for chunk in self.chunks:
            doc = self.corpus.docs[chunk.doc_id]
            if repo is not None and doc.repo != repo:
                continue
            if path is not None and not (doc.path == path or fnmatch.fnmatch(doc.path, str(path))):
                continue
            if kind is not None and chunk.meta.get("kind") != kind:
                continue
            allowed.add(chunk.chunk_id)
        return allowed

    # ------------------------------------------------------------------ helpers
    def _citation(self, chunk: Chunk, score: float) -> Citation:
        return Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            score=float(score),
        )

    def _context(self, citations: Iterable[Citation], budget_tokens: int) -> str:
        blocks: list[str] = []
        used = 0
        for citation in citations:
            chunk = self.chunk_by_id.get(citation.chunk_id)
            if chunk is None:
                continue
            tokens = count_tokens(chunk.text)
            if blocks and used + tokens > budget_tokens:
                break
            if not blocks and tokens > budget_tokens:
                text = " ".join(chunk.text.split())[: budget_tokens * 6]
                blocks.append(f"[{chunk.chunk_id}]\n{text}")
                break
            blocks.append(f"[{chunk.chunk_id}]\n{chunk.text}")
            used += tokens
        return "\n\n".join(blocks)

    def _node_citations(self, nodes: Iterable[Node], score: float = 0.0) -> list[Citation]:
        citations: dict[str, Citation] = {}
        for node in nodes:
            source = node.source
            span = GoldSpan(
                doc_id=source["doc_id"],
                start_line=int(source["start_line"]),
                end_line=int(source["end_line"]),
            )
            for chunk in chunks_for_span(span, self.chunks):
                citations.setdefault(chunk.chunk_id, self._citation(chunk, score))
        return list(citations.values())

    def _name_matches(self, query: str) -> list[Node]:
        query_lower = query.lower()
        matches: list[Node] = []
        for node in self.nodes:
            if not node.name:
                continue
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(node.name.lower())}(?![A-Za-z0-9_])"
            if re.search(pattern, query_lower):
                matches.append(node)
        matches.sort(key=lambda node: (-len(node.name), node.id))
        return matches

    def _seed_nodes(self, query: str, k: int) -> list[Node]:
        """Link the question to seed nodes.

        CI node names are exact identifiers, so an explicit name in the
        question is the strongest signal and is used first.  Otherwise the
        semantic chunk index proposes hits, and those hits are mapped to the
        most specific node whose source span overlaps them.  A file node is
        used only when no job/template/doc node overlaps (e.g. an
        ``include:`` block), because a file node spans the whole file.
        """
        name_matches = self._name_matches(query)
        if name_matches:
            return name_matches[:k]
        citations = self.seed_index.search(query, k)
        specific: dict[str, tuple[Node, int]] = {}
        files: dict[str, tuple[Node, int]] = {}
        for citation in citations:
            for node in self.nodes:
                if node.source.get("doc_id") != citation.doc_id:
                    continue
                overlap = (
                    min(node.source.get("end_line", 0), citation.end_line)
                    - max(node.source.get("start_line", 0), citation.start_line)
                    + 1
                )
                if overlap < 1:
                    continue
                bucket = specific if node.kind in {"job", "template", "doc"} else files
                if node.kind != "file" and node.kind not in {"job", "template", "doc"}:
                    continue
                existing = bucket.get(node.id)
                if existing is None or overlap > existing[1]:
                    bucket[node.id] = (node, overlap)
        chosen = list((specific or files).values())
        chosen.sort(
            key=lambda item: (
                -item[1],
                item[0].source.get("end_line", 0) - item[0].source.get("start_line", 0),
                item[0].id,
            )
        )
        seeds = [node for node, _overlap in chosen[:k]]
        if seeds:
            return seeds
        # Name-level fallback for tiny fixtures where the hash embedder misses.
        query_lower = query.lower()
        by_name: dict[str, Node] = {}
        for node in self.nodes:
            if node.name and node.name.lower() in query_lower:
                by_name.setdefault(node.id, node)
        return list(by_name.values())[:k]

    def _traverse(
        self,
        start_ids: Iterable[str],
        hops: int,
        edge_types: set[str] | None,
    ) -> tuple[list[Node], list[Edge], list[tuple[str, str | None]]]:
        seen: set[str] = set()
        order: list[Node] = []
        traversed: list[Edge] = []
        steps: list[tuple[str, str | None]] = []
        queue: deque[tuple[str, int, str | None]] = deque(
            (node_id, 0, None) for node_id in start_ids
        )
        while queue:
            node_id, depth, via = queue.popleft()
            if node_id in seen:
                continue
            node = self.node_by_id.get(node_id)
            if node is None:
                continue
            seen.add(node_id)
            order.append(node)
            steps.append((node_id, via))
            if depth >= hops:
                continue
            for edge in self.edge_by_nodes.get(node_id, []):
                if edge_types is not None and edge.kind not in edge_types:
                    continue
                other = edge.dst if edge.src == node_id else edge.src
                if other in seen:
                    continue
                traversed.append(edge)
                queue.append((other, depth + 1, edge.kind))
        return order, traversed, steps

    # ------------------------------------------------------------------ tools
    def search(
        self, query: str, k: int = 10, filter_spec: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not query:
            raise ToolError("search.query must be non-empty")
        allowed = self._allowed_ids(filter_spec)
        if self.lexical is not None:
            citations = self.lexical.search(query, k, allowed)
        elif self.flat is not None:
            citations = self.flat.search(query, k, allowed)
        else:  # pragma: no cover - construction guarantees one
            raise ToolError("no retriever configured")
        context = self._context(citations, self.context_budget_tokens)
        return {
            "citations": [citation.to_dict() for citation in citations],
            "context": context,
            "stats": {
                "tokens": 0,
                "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
            },
        }

    def graph_search(self, query: str, budget_tokens: int, k: int = 10) -> dict[str, Any]:
        started = time.perf_counter()
        if not query:
            raise ToolError("graph_search.query must be non-empty")
        if budget_tokens < 1:
            raise ToolError("graph_search.budget_tokens must be >= 1")
        seeds = self._seed_nodes(query, k)
        if not seeds:
            return {
                "citations": [],
                "nodes": [],
                "context": "",
                "stats": {
                    "tokens": 0,
                    "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "hops_used": 0,
                },
            }
        selected, _edges, _steps = self._traverse(
            (node.id for node in seeds), hops=1, edge_types=None
        )
        citations: dict[str, Citation] = {}
        for node in selected:
            for citation in self._node_citations([node], score=1.0):
                citations.setdefault(citation.chunk_id, citation)
        ordered = sorted(citations.values(), key=lambda c: (-c.score, c.chunk_id))
        context = self._context(ordered, budget_tokens)
        return {
            "citations": [citation.to_dict() for citation in ordered],
            "nodes": [node.id for node in selected],
            "context": context,
            "stats": {
                "tokens": 0,
                "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "hops_used": 1,
            },
        }

    def expand(
        self,
        node_ids: list[str],
        hops: int = 1,
        edge_types: list[str] | None = None,
        budget_tokens: int = 1200,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not node_ids:
            raise ToolError("expand.node_ids must be non-empty")
        if hops < 0:
            raise ToolError("expand.hops must be >= 0")
        if budget_tokens < 1:
            raise ToolError("expand.budget_tokens must be >= 1")
        unknown = [node_id for node_id in node_ids if node_id not in self.node_by_id]
        if unknown:
            raise ToolError(f"expand: unknown node ids {unknown[:5]}")
        selected, traversed, _steps = self._traverse(
            node_ids, hops=hops, edge_types=set(edge_types) if edge_types else None
        )
        citations = self._node_citations(selected)
        citations.sort(key=lambda c: c.chunk_id)
        return {
            "citations": [citation.to_dict() for citation in citations],
            "nodes": [node.to_dict() for node in selected],
            "edges": [edge.to_dict() for edge in traversed],
            "context": self._context(citations, budget_tokens),
            "stats": {
                "tokens": 0,
                "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "hops_used": hops,
            },
        }

    def _find_anchor(self, anchor: str, kind: str) -> Node | None:
        if anchor in self.node_by_id:
            return self.node_by_id[anchor]
        for node in self.nodes:
            if node.kind != kind:
                continue
            if node.name == anchor or node.name.lower() == anchor.lower():
                return node
        if kind == "include":
            path = anchor.lstrip("/")
            for node in self.nodes:
                if node.kind == "file" and node.name.lstrip("/") == path:
                    return node
        return None

    def resolve(self, anchor: str, kind: str) -> dict[str, Any]:
        started = time.perf_counter()
        if kind not in RESOLVE_KINDS:
            raise ToolError(f"resolve.kind must be one of {RESOLVE_KINDS}")
        start_node = self._find_anchor(anchor, kind)
        if start_node is None:
            raise ToolError(f"resolve: no {kind} named {anchor!r}")
        chain_nodes: list[Node] = [start_node]
        steps = [{"node_id": start_node.id, "via": None, "detail": start_node.kind}]
        seen = {start_node.id}
        current = start_node
        # Deterministic depth-first chain.  The order encodes the semantic
        # question: includes point outward, extends point to the base, needs
        # point to prerequisites, variables/stages point to the declaration.
        preferred = {
            "include": ["include"],
            "job": ["extends", "reference", "needs", "stage", "variable", "artifact", "trigger"],
            "template": ["extends", "reference", "variable", "stage"],
            "variable": ["variable"],
        }[kind]
        for _ in range(16):
            moved = False
            for edge_kind in preferred:
                candidates = [
                    edge
                    for edge in self.edge_by_nodes.get(current.id, [])
                    if edge.kind == edge_kind
                    and (edge.src == current.id or edge_kind == "variable")
                ]
                for edge in candidates:
                    other_id = edge.dst if edge.src == current.id else edge.src
                    if other_id in seen:
                        continue
                    other = self.node_by_id.get(other_id)
                    if other is None:
                        continue
                    seen.add(other_id)
                    chain_nodes.append(other)
                    steps.append(
                        {
                            "node_id": other_id,
                            "via": edge_kind,
                            "detail": other.name,
                        }
                    )
                    current = other
                    moved = True
                    break
                if moved:
                    break
            if not moved:
                break
        citations = self._node_citations(chain_nodes)
        return {
            "record": start_node.to_dict(),
            "chain": steps,
            "citations": [citation.to_dict() for citation in citations],
            "stats": {
                "tokens": 0,
                "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
            },
        }

    def fetch(self, citation_ids: list[str]) -> dict[str, Any]:
        started = time.perf_counter()
        if not citation_ids:
            raise ToolError("fetch.citation_ids must be non-empty")
        documents: list[dict[str, Any]] = []
        for citation_id in citation_ids:
            chunk = self.chunk_by_id.get(citation_id)
            if chunk is None:
                raise ToolError(f"fetch: unknown citation {citation_id!r}")
            documents.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "score": 0.0,
                    "text": chunk.text,
                }
            )
        return {
            "documents": documents,
            "stats": {
                "tokens": 0,
                "took_ms": round((time.perf_counter() - started) * 1000.0, 3),
            },
        }

    # ------------------------------------------------------------------ contract
    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "search",
                "description": "Dense or lexical search over chunks. Returns chunk-level citations.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 10},
                        "filter": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "repo": {"type": "string"},
                                        "path": {"type": "string"},
                                        "kind": {"type": "string"},
                                    },
                                },
                                {"type": "null"},
                            ]
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "graph_search",
                "description": "Seed a graph from the question and expand one hop.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "budget_tokens": {"type": "integer"},
                        "k": {"type": "integer", "default": 10},
                    },
                    "required": ["query", "budget_tokens"],
                },
            },
            {
                "name": "expand",
                "description": "Expand graph nodes by a bounded number of hops.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "node_ids": {"type": "array", "items": {"type": "string"}},
                        "hops": {"type": "integer", "default": 1},
                        "edge_types": {
                            "anyOf": [
                                {"type": "array", "items": {"type": "string"}},
                                {"type": "null"},
                            ]
                        },
                        "budget_tokens": {"type": "integer"},
                    },
                    "required": ["node_ids", "budget_tokens"],
                },
            },
            {
                "name": "resolve",
                "description": "Deterministic traversal of a named job, include, template or variable.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "anchor": {"type": "string"},
                        "kind": {"type": "string", "enum": list(RESOLVE_KINDS)},
                    },
                    "required": ["anchor", "kind"],
                },
            },
            {
                "name": "fetch",
                "description": "Fetch the full text of cited chunks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"citation_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["citation_ids"],
                },
            },
        ]

    def tool_schemas_for_llm(self, names: Iterable[str]) -> list[dict[str, Any]]:
        wanted = set(names)
        definitions = []
        for definition in self.tool_definitions():
            if definition["name"] not in wanted:
                continue
            definitions.append(
                {
                    "name": definition["name"],
                    "description": definition["description"],
                    "parameters": definition["inputSchema"],
                }
            )
        return definitions

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "search":
            return self.search(
                query=arguments["query"],
                k=int(arguments.get("k", 10)),
                filter_spec=arguments.get("filter"),
            )
        if name == "graph_search":
            return self.graph_search(
                query=arguments["query"],
                budget_tokens=int(arguments["budget_tokens"]),
                k=int(arguments.get("k", 10)),
            )
        if name == "expand":
            return self.expand(
                node_ids=list(arguments["node_ids"]),
                hops=int(arguments.get("hops", 1)),
                edge_types=arguments.get("edge_types"),
                budget_tokens=int(arguments["budget_tokens"]),
            )
        if name == "resolve":
            return self.resolve(str(arguments["anchor"]), str(arguments["kind"]))
        if name == "fetch":
            return self.fetch(list(arguments["citation_ids"]))
        raise ToolError(f"unknown tool {name!r}; available={TOOL_NAMES}")


def create_server(
    config_path: Path,
    *,
    corpus_name: str,
    chunker: str,
    retriever: str,
    graph_variant: str,
    context_budget_tokens: int | None = None,
) -> MCPServer:
    config = load_config(config_path)
    processed = Path(config.get("paths", {}).get("processed", "data/processed"))
    corpus = load_processed(processed / corpus_name, corpus_name)
    embedder = embedder_from_config(config.get("embedding", {"kind": "fixture"}))
    budget = (
        context_budget_tokens
        if context_budget_tokens is not None
        else int(config.get("context_budget_tokens", 1200))
    )
    return MCPServer(
        corpus,
        chunker=chunker,
        retriever=retriever,
        graph_variant=graph_variant,
        embedder=embedder,
        context_budget_tokens=budget,
    )


def _jsonrpc_response(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _jsonrpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def serve_stdio(server: MCPServer) -> int:
    """Minimal MCP JSON-RPC over stdio; enough for any standard MCP client."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps(_jsonrpc_error(None, -32700, str(exc))) + "\n")
            sys.stdout.flush()
            continue
        method = request.get("method")
        request_id = request.get("id")
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ir-bench-local", "version": "0.1.0"},
            }
            response = _jsonrpc_response(request_id, result)
        elif method in {"notifications/initialized", "initialized"}:
            continue
        elif method == "ping":
            response = _jsonrpc_response(request_id, {})
        elif method == "tools/list":
            response = _jsonrpc_response(request_id, {"tools": server.tool_definitions()})
        elif method == "tools/call":
            params = request.get("params") or {}
            try:
                result = server.call_tool(
                    str(params.get("name")), dict(params.get("arguments") or {})
                )
                response = _jsonrpc_response(
                    request_id,
                    {
                        "content": [
                            {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                        ],
                        "structuredContent": result,
                        "isError": False,
                    },
                )
            except (ToolError, KeyError, TypeError, ValueError) as exc:
                response = _jsonrpc_response(
                    request_id,
                    {
                        "content": [{"type": "text", "text": f"tool error: {exc}"}],
                        "isError": True,
                    },
                )
        else:
            response = _jsonrpc_error(request_id, -32601, f"method not found: {method}")
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunker", default="per_job")
    parser.add_argument("--retriever", default="vector", choices=["vector", "lexical"])
    parser.add_argument("--graph-variant", default="exact")
    parser.add_argument("--stdio", action="store_true")
    args = parser.parse_args(argv)
    server = create_server(
        args.config,
        corpus_name=args.corpus,
        chunker=args.chunker,
        retriever=args.retriever,
        graph_variant=args.graph_variant,
    )
    if args.stdio:
        return serve_stdio(server)
    print(json.dumps({"tools": server.tool_definitions()}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
