"""GraphRAG-Bench loader stub.

The 'novel' split is not vendored in this skeleton.  The loader raises rather
than returning an empty corpus, so a full run cannot silently become a pilot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Never


def load_graphrag_bench(raw_dir: Path) -> Never:
    raise NotImplementedError(
        "GraphRAG-Bench loader is a stub. Implement the 'novel' split loader under "
        f"{raw_dir} and preserve source line spans for the gold evidence; do not "
        "derive gold answers from retriever output."
    )
