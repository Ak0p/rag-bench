"""Deterministic test doubles.

``ScriptedLLM`` is not a language model.  It exercises the same tool-calling
interface as the real client, records local token counts, and makes the pilot
reproducible without an API key.  It sees only the tool surface and the prior
tool results; it never sees gold spans.
"""

from __future__ import annotations

import json
from typing import Any

from arms.llm import LLMResponse, ToolCall
from contracts.tokens import count_tokens


class ScriptedLLM:
    def __init__(self, context_budget_tokens: int = 1200) -> None:
        self.context_budget_tokens = context_budget_tokens
        self._qid = ""
        self._question = ""
        self._seed = 0
        self._step = 0
        self._plan: list[str] = []
        self._last_tool_name = ""

    def reset(self, qid: str, question: str, seed: int) -> None:
        self._qid = qid
        self._question = question
        self._seed = seed
        self._step = 0
        self._plan = []
        self._last_tool_name = ""

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _last_payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
        for message in reversed(messages):
            if message.get("role") != "tool":
                continue
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
        return {}

    @staticmethod
    def _citations(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            for citation in payload.get("citations") or []:
                if isinstance(citation, dict) and citation.get("chunk_id"):
                    found.setdefault(citation["chunk_id"], citation)
            for document in payload.get("documents") or []:
                if isinstance(document, dict) and document.get("chunk_id"):
                    found.setdefault(document["chunk_id"], document)
        return list(found.values())

    def _plan_for(self, names: set[str]) -> list[str]:
        if "graph_search" in names:
            return ["graph_search", "expand", "fetch", "expand"]
        if "resolve" in names:
            return ["resolve", "fetch"]
        if "search" in names:
            return ["search", "fetch", "search_refined", "fetch"]
        return []

    def _final(self, messages: list[dict[str, Any]], content: str | None = None) -> LLMResponse:
        citations = self._citations(messages)
        if citations:
            # Seed changes which citations the agent places in the final
            # context, not which citations were returned within budget.
            start = self._seed % min(3, len(citations))
            ordered = citations[start:] + citations[:start]
            selected = ordered[:6]
            cited_ids = [citation["chunk_id"] for citation in selected]
            contexts = []
            for message in reversed(messages):
                if message.get("role") == "tool":
                    try:
                        payload = json.loads(message.get("content") or "{}")
                    except json.JSONDecodeError:
                        continue
                    if payload.get("context"):
                        contexts.append(payload["context"])
                    if payload.get("documents"):
                        contexts.extend(
                            document.get("text", "")
                            for document in payload["documents"]
                            if isinstance(document, dict)
                        )
                    if contexts:
                        break
            answer = (contexts[0] if contexts else "").strip()
            answer = " ".join(answer.split())[:320]
            if not answer:
                answer = "INSUFFICIENT_CONTEXT"
            content = f"{answer}\nCITED: {', '.join(cited_ids)}"
        else:
            content = (content or "INSUFFICIENT_CONTEXT") + "\nCITED:"
        prompt_tokens = count_tokens(json.dumps(messages, ensure_ascii=False))
        completion_tokens = count_tokens(content)
        return LLMResponse(
            content=content,
            tool_calls=(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _tool(
        self, name: str, arguments: dict[str, Any], messages: list[dict[str, Any]]
    ) -> LLMResponse:
        call = ToolCall(
            id=f"{self._qid or 'q'}-{self._step}",
            name=name,
            arguments=arguments,
        )
        self._step += 1
        self._last_tool_name = name
        content = json.dumps({"tool": name, "arguments": arguments}, sort_keys=True)
        return LLMResponse(
            content="",
            tool_calls=(call,),
            prompt_tokens=count_tokens(json.dumps(messages, ensure_ascii=False)),
            completion_tokens=count_tokens(content),
        )

    # ------------------------------------------------------------------ protocol
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> LLMResponse:
        if not self._question:
            for message in messages:
                if message.get("role") == "user":
                    text = str(message.get("content", ""))
                    self._question = text.split("Question:", 1)[-1].split("\n", 1)[0].strip()
                    break
        names = {tool["name"] for tool in tools} if tools else set()
        if not names:
            return self._final(messages)
        if not self._plan:
            self._plan = self._plan_for(names)
        if self._step >= len(self._plan):
            return self._final(messages)

        action = self._plan[self._step]
        payload = self._last_payload(messages)

        if action == "search":
            return self._tool("search", {"query": self._question, "k": 10}, messages)
        if action == "search_refined":
            context = str(payload.get("context") or "")
            hint = " ".join(context.split()[:20])
            query = f"{self._question} {hint}".strip()
            return self._tool("search", {"query": query, "k": 10}, messages)
        if action == "fetch":
            citations = self._citations(messages)
            if not citations:
                return self._final(messages)
            ids = [citation["chunk_id"] for citation in citations[:5]]
            return self._tool("fetch", {"citation_ids": ids}, messages)
        if action == "graph_search":
            return self._tool(
                "graph_search",
                {
                    "query": self._question,
                    "budget_tokens": self.context_budget_tokens,
                    "k": 10,
                },
                messages,
            )
        if action == "expand":
            nodes = payload.get("nodes") or []
            node_ids = [
                node if isinstance(node, str) else node.get("id")
                for node in nodes
                if isinstance(node, (str, dict))
            ]
            node_ids = [node_id for node_id in node_ids if node_id]
            if not node_ids:
                citations = self._citations(messages)
                if not citations:
                    return self._final(messages)
                return self._tool(
                    "fetch",
                    {"citation_ids": [c["chunk_id"] for c in citations[:5]]},
                    messages,
                )
            return self._tool(
                "expand",
                {
                    "node_ids": node_ids[:10],
                    "hops": 1,
                    "budget_tokens": self.context_budget_tokens,
                },
                messages,
            )
        if action == "resolve":
            # Rendered only if someone accidentally gives the scripted flat
            # policy a resolve surface; the structured baseline is a separate
            # deterministic runner in arms/loop.py.
            return self._tool("resolve", {"anchor": self._question[:40], "kind": "job"}, messages)
        return self._final(messages)
