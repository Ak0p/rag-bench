"""One agent loop, two parameters.

``AgentLoop`` is the only implementation of arms A/B/C/D.  It differs only in
the tool surface it is given and the hard ``max_tool_calls`` budget.  The prompt,
the stop condition and the citation accounting are shared.

``StructuredRunner`` is the separate deterministic CI baseline (arm S): parse
and traverse, no LLM.  It is not a fourth agent implementation.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from arms.llm import LLMClient, LLMError
from arms.prompts import build_messages
from contracts.schemas import Citation
from server.mcp_server import ToolError
from server.tools import LocalToolSurface

CITATION_RE = re.compile(r"\[chunk:([^\]]+)\]")
CITED_LINE_RE = re.compile(r"CITED:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass
class ArmRun:
    qid: str
    answer: str
    citations_union: list[Citation] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)
    tool_calls: int = 0
    stop_reason: str = "final"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    server_tokens: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _result_citations(result: dict[str, Any]) -> list[Citation]:
    citations: list[Citation] = []
    for row in result.get("citations") or []:
        citations.append(Citation(**row))
    for row in result.get("documents") or []:
        citations.append(
            Citation(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                score=float(row.get("score", 0.0)),
            )
        )
    return citations


def parse_cited_ids(content: str) -> list[str]:
    ids: list[str] = []
    for match in CITATION_RE.finditer(content):
        ids.append(match.group(1).strip())
    match = CITED_LINE_RE.search(content)
    if match:
        ids.extend(part.strip() for part in match.group(1).split(",") if part.strip())
    seen: set[str] = set()
    ordered = []
    for identifier in ids:
        if identifier not in seen:
            seen.add(identifier)
            ordered.append(identifier)
    return ordered


class AgentLoop:
    def __init__(
        self,
        surface: LocalToolSurface | Any,
        llm: LLMClient,
        *,
        max_tool_calls: int,
        context_budget_tokens: int = 1200,
        seed: int = 0,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1")
        self.surface = surface
        self.llm = llm
        self.max_tool_calls = max_tool_calls
        self.context_budget_tokens = context_budget_tokens
        self.seed = seed

    def run(self, qid: str, question: str) -> ArmRun:
        if hasattr(self.llm, "reset"):
            self.llm.reset(qid, question, self.seed)  # type: ignore[attr-defined]
        messages = build_messages(question, self.max_tool_calls)
        citations: dict[str, Citation] = {}
        trace: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        server_tokens = 0
        calls = 0
        answer = ""
        stop_reason: str | None = None
        error: str | None = None

        try:
            while True:
                tools = self.surface.tool_schemas() if calls < self.max_tool_calls else None
                response = self.llm.complete(messages, tools)
                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens
                if not response.tool_calls:
                    answer = response.content
                    break
                if calls >= self.max_tool_calls:
                    # A tool call after the hard budget is not executed.  Its
                    # content is the only thing left to record.
                    answer = response.content
                    stop_reason = "max_tool_calls"
                    break

                executed: list[tuple[Any, dict[str, Any]]] = []
                for call in response.tool_calls:
                    if calls >= self.max_tool_calls:
                        break
                    result = self.surface.call_tool(call.name, call.arguments)
                    calls += 1
                    executed.append((call, result))
                    for citation in _result_citations(result):
                        citations.setdefault(citation.chunk_id, citation)
                    stats = result.get("stats") or {}
                    server_tokens += int(stats.get("tokens", 0))
                    trace.append(
                        {
                            "tool": call.name,
                            "arguments": call.arguments,
                            "citations": len(
                                result.get("citations") or result.get("documents") or []
                            ),
                            "tokens": int(stats.get("tokens", 0)),
                            "took_ms": float(stats.get("took_ms", 0.0)),
                        }
                    )
                if not executed:
                    answer = response.content
                    stop_reason = "max_tool_calls"
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments, sort_keys=True),
                                },
                            }
                            for call, _result in executed
                        ],
                    }
                )
                for call, result in executed:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": json.dumps(result, ensure_ascii=False, sort_keys=True),
                        }
                    )
        except (ToolError, LLMError) as exc:
            error = str(exc)
            stop_reason = "error"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            stop_reason = "error"
            print(f"{qid}: arm error: {error}", file=sys.stderr)

        if stop_reason is None:
            stop_reason = "budget_exhausted" if calls >= self.max_tool_calls else "final"
        cited = parse_cited_ids(answer) if stop_reason != "error" else []
        return ArmRun(
            qid=qid,
            answer=answer,
            citations_union=list(citations.values()),
            cited_chunk_ids=cited,
            tool_calls=calls,
            stop_reason=stop_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            server_tokens=server_tokens,
            trace=trace,
            error=error,
        )


class StructuredRunner:
    """Deterministic resolve/fetch baseline.  No LLM, no free-form query rewriting."""

    def __init__(
        self,
        surface: LocalToolSurface,
        *,
        max_tool_calls: int = 5,
        known_names: list[str] | None = None,
    ) -> None:
        self.surface = surface
        self.max_tool_calls = max_tool_calls
        self.known_names = sorted(set(known_names or []), key=len, reverse=True)

    def _anchor(self, question: str) -> tuple[str, str] | None:
        for name in self.known_names:
            if len(name) < 3:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", question, re.I):
                if name.startswith("."):
                    kind = "template"
                elif "/" in name or name.endswith((".yml", ".yaml")):
                    kind = "include"
                elif name.upper() == name and "_" in name:
                    kind = "variable"
                else:
                    kind = "job"
                return name, kind
        match = re.search(r"`([^`]+)`", question)
        if match:
            return match.group(1), "job"
        return None

    def run(self, qid: str, question: str) -> ArmRun:
        anchor = self._anchor(question)
        if anchor is None:
            return ArmRun(
                qid=qid,
                answer="INSUFFICIENT_CONTEXT\nCITED:",
                stop_reason="final",
            )
        anchor_name, kind = anchor
        trace: list[dict[str, Any]] = []
        citations: dict[str, Citation] = {}
        try:
            resolved = self.surface.call_tool("resolve", {"anchor": anchor_name, "kind": kind})
            trace.append(
                {
                    "tool": "resolve",
                    "arguments": {"anchor": anchor_name, "kind": kind},
                    "citations": len(resolved.get("citations") or []),
                    "tokens": int((resolved.get("stats") or {}).get("tokens", 0)),
                    "took_ms": float((resolved.get("stats") or {}).get("took_ms", 0.0)),
                }
            )
            for row in resolved.get("citations") or []:
                citations.setdefault(row["chunk_id"], Citation(**row))
            ids = list(citations)[:5]
            documents: list[dict[str, Any]] = []
            calls = 1
            if ids and calls < self.max_tool_calls:
                fetched = self.surface.call_tool("fetch", {"citation_ids": ids})
                calls += 1
                documents = list(fetched.get("documents") or [])
                trace.append(
                    {
                        "tool": "fetch",
                        "arguments": {"citation_ids": ids},
                        "citations": len(documents),
                        "tokens": int((fetched.get("stats") or {}).get("tokens", 0)),
                        "took_ms": float((fetched.get("stats") or {}).get("took_ms", 0.0)),
                    }
                )
            cited = [row["chunk_id"] for row in documents] or ids
            answer = (
                " ".join((documents[0].get("text", "") if documents else "").split())[:320]
                or "INSUFFICIENT_CONTEXT"
            )
            return ArmRun(
                qid=qid,
                answer=f"{answer}\nCITED: {', '.join(cited)}",
                citations_union=list(citations.values()),
                cited_chunk_ids=cited,
                tool_calls=calls,
                stop_reason="final",
                server_tokens=0,
                trace=trace,
            )
        except ToolError as exc:
            return ArmRun(
                qid=qid,
                answer="INSUFFICIENT_CONTEXT\nCITED:",
                tool_calls=len(trace),
                stop_reason="error",
                trace=trace,
                error=str(exc),
            )
