"""Cheap, deterministic token counting.

The experiment reports token counts from three places: the LLM client's usage
object (real runs), the MCP server's ``stats.tokens``, and local index/build
accounting.  This module is only the last one: a documented, reproducible
approximation used by the mock and by chunk metadata.  It never replaces an API
usage field.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Split identifiers on underscores while keeping the original token too."""
    tokens: list[str] = []
    for match in _WORD.finditer(text.lower()):
        token = match.group(0)
        tokens.append(token)
        if "_" in token:
            tokens.extend(part for part in token.split("_") if part)
    return tokens


def count_tokens(text: str) -> int:
    """Deterministic local token estimate (whitespace-word plus punctuation)."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))
