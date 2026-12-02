"""Two chunkers behind one protocol.

``per_job`` is the main CI grid.  It emits one chunk per top-level YAML block:
jobs and templates, plus ``include``/``variables``/``stages``/``default``
blocks.  The extra config blocks are deliberate.  A graph edge for an
``include:`` or a global variable has a source span; invariant 2 requires every
tool citation to be a chunk, so those spans must belong to a chunk even in a
job-structured file.

``line_window`` is the sensitivity strip.  It is intentionally naive and has no
knowledge of YAML.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from contracts.schemas import Chunk, Document
from contracts.tokens import count_tokens
from corpus.parse_yaml import ParsedFile


class Chunker(Protocol):
    name: str

    def chunk(self, doc: Document, parsed: ParsedFile | None) -> list[Chunk]: ...


def _chunk_id(doc_id: str, start_line: int, end_line: int) -> str:
    return f"{doc_id}#L{start_line}-L{end_line}"


def _text_slice(lines: Sequence[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[start_line - 1 : end_line])


class PerJobChunker:
    name = "per_job"

    def chunk(self, doc: Document, parsed: ParsedFile | None) -> list[Chunk]:
        if parsed is None:
            raise ValueError(f"{doc.doc_id}: per_job needs a parsed YAML file")
        lines = doc.text.splitlines()
        chunks: list[Chunk] = []
        for block in parsed.blocks:
            if block.start_line < 1 or block.end_line < block.start_line:
                raise ValueError(f"{doc.doc_id}:{block.name}: invalid block span")
            text = _text_slice(lines, block.start_line, block.end_line)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc.doc_id, block.start_line, block.end_line),
                    doc_id=doc.doc_id,
                    start_line=block.start_line,
                    end_line=block.end_line,
                    text=text,
                    meta={
                        "chunker": self.name,
                        "n_tokens": count_tokens(text),
                        "kind": block.kind,
                        "name": block.name,
                    },
                )
            )
        return chunks


class LineWindowChunker:
    name = "line_window"

    def __init__(self, window_lines: int = 40, stride_lines: int = 30) -> None:
        if window_lines < 1 or stride_lines < 1:
            raise ValueError("window_lines and stride_lines must be positive")
        self.window_lines = window_lines
        self.stride_lines = stride_lines

    def chunk(self, doc: Document, parsed: ParsedFile | None = None) -> list[Chunk]:
        lines = doc.text.splitlines()
        n_lines = len(lines)
        if n_lines == 0:
            return []
        chunks: list[Chunk] = []
        start = 0
        while start < n_lines:
            end = min(start + self.window_lines, n_lines)
            text = "\n".join(lines[start:end])
            if text.strip():
                start_line = start + 1
                end_line = end
                chunks.append(
                    Chunk(
                        chunk_id=_chunk_id(doc.doc_id, start_line, end_line),
                        doc_id=doc.doc_id,
                        start_line=start_line,
                        end_line=end_line,
                        text=text,
                        meta={
                            "chunker": self.name,
                            "n_tokens": count_tokens(text),
                            "window_lines": self.window_lines,
                            "stride_lines": self.stride_lines,
                        },
                    )
                )
            start += self.stride_lines
        return chunks


def chunker_from_name(name: str) -> Chunker:
    if name == "per_job":
        return PerJobChunker()
    if name == "line_window":
        return LineWindowChunker()
    raise ValueError(f"unknown chunker {name!r}")


def chunk_documents(
    docs: Iterable[Document],
    chunker: Chunker,
    parsed: dict[str, ParsedFile] | None = None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in sorted(docs, key=lambda item: item.doc_id):
        chunks.extend(chunker.chunk(doc, (parsed or {}).get(doc.doc_id)))
    chunks.sort(key=lambda chunk: (chunk.doc_id, chunk.start_line, chunk.end_line))
    return chunks
