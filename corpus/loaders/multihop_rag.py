"""MultiHop-RAG loader stub.

The pilot does not download or parse MultiHop-RAG.  Selecting this loader must
fail before a partial corpus is silently substituted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Never


def load_multihop_rag(raw_dir: Path) -> Never:
    raise NotImplementedError(
        "MultiHop-RAG loader is a stub. Implement the official repository loader "
        f"under {raw_dir} and map its supporting facts to queries.jsonl gold_spans "
        "before running configs/full.yaml."
    )
