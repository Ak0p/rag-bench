"""The one prompt template used by every arm.

The tool descriptions are supplied by the MCP surface, not by this file.  The
only differences between A/B/C/D at the LLM boundary are the available tool
names and the hard budget enforced by ``AgentLoop``.
"""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are a retrieval agent answering a question from a retrieved corpus.
Use the available tools to gather evidence. Each tool returns chunk-level citations
with a chunk_id, document id and source line span. Do not invent citations.

When you have enough evidence, stop calling tools and answer. Put the chunk ids you
actually used on a final line exactly like:
CITED: <chunk_id>, <chunk_id>

Keep the answer short. If the tools did not return evidence, answer
INSUFFICIENT_CONTEXT and leave the CITED line empty.
"""


def build_messages(question: str, max_tool_calls: int) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Hard tool-call budget: {max_tool_calls}. "
                "The budget includes every tool call; it is not a hint."
            ),
        },
    ]
