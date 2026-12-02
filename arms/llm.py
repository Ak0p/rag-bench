"""LLM client protocol and the real OpenAI-compatible client.

The mock lives in ``server.mocks`` so the test double is next to the mock MCP
server.  Nothing here imports an agent framework.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(RuntimeError):
    """The LLM call failed or returned an unusable response."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int
    completion_tokens: int


class LLMClient(Protocol):
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """Minimal ``/chat/completions`` client with usage accounting.

    Token counts come from the response's ``usage`` object.  A missing usage
    object is an error, not something to estimate.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        revision: str = "",
        temperature: float = 0.0,
        timeout_s: float = 120.0,
    ) -> None:
        if temperature != 0.0:
            raise LLMError("the experiment fixes temperature at 0.0")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = f"{model}@{revision}" if revision else model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout_s = timeout_s

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": tool} for tool in tools]
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        choices = data.get("choices")
        if not choices:
            raise LLMError(f"LLM response has no choices: {data}")
        message = choices[0].get("message") or {}
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            function = raw_call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                raise LLMError(f"invalid tool arguments: {function.get('arguments')!r}") from exc
            if not isinstance(arguments, dict):
                raise LLMError("tool arguments must be a JSON object")
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call-{len(calls)}"),
                    name=str(function.get("name") or ""),
                    arguments=arguments,
                )
            )
        usage = data.get("usage")
        if not isinstance(usage, dict) or "prompt_tokens" not in usage:
            raise LLMError("LLM response is missing usage.prompt_tokens; refusing to estimate")
        return LLMResponse(
            content=str(message.get("content") or ""),
            tool_calls=tuple(calls),
            prompt_tokens=int(usage["prompt_tokens"]),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )
