"""Build processed artefacts from the pinned raw fixture.

This module never reaches the network.  ``corpus.fetch`` is the only network
path, and it is a one-time setup command.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from contracts.schemas import (
    Document,
    IndexCost,
    read_queries,
    write_jsonl,
)
from contracts.span_to_chunk import spans_to_chunk_ids
from contracts.validate import validate_chunk, validate_document, validate_query
from corpus.chunks import Chunker, chunk_documents, chunker_from_name
from corpus.fetch import FixtureManifest, ensure_fixture
from corpus.graph_build import (
    BuiltGraph,
    GraphConfig,
    augment_graph,
    build_exact_graph,
    build_text_graph,
)
from corpus.parse_yaml import (
    IncludeProvider,
    parse_repo,
    resolve_extends,
    resolve_includes,
)
from index.bm25 import BM25Index
from index.embedder import Embedder, embedder_from_config
from index.flat import FlatIndex


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    kind: str  # ci | text
    raw: Path
    chunkers: tuple[str, ...]
    main_chunker: str
    graph_variants: tuple[str, ...]
    arm_graph_variant: str


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise BuildError(f"{path}: config must be a mapping")
    return config


def _doc_id(repo: str, commit: str, path: str) -> str:
    return f"{repo}@{commit[:12]}:{path}"


def _read_text(path: Path) -> str:
    # Normalise line endings so the line spans in the contract are stable.
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")


def load_ci_docs(raw_dir: Path) -> tuple[dict[str, Document], FixtureManifest]:
    manifest_path = raw_dir / "manifest.json"
    manifest = ensure_fixture(manifest_path)
    docs: dict[str, Document] = {}
    for repo in manifest.repos:
        repo_dir = raw_dir / repo.dest
        for path in sorted(repo_dir.rglob("*.yml")) + sorted(repo_dir.rglob("*.yaml")):
            relative = path.relative_to(repo_dir).as_posix()
            doc_id = _doc_id(repo.name, repo.commit, relative)
            docs[doc_id] = Document(
                doc_id=doc_id,
                repo=repo.name,
                commit=repo.commit,
                path=relative,
                text=_read_text(path),
            )
    for doc in docs.values():
        validate_document(doc)
    return docs, manifest


class FixtureIncludeProvider(IncludeProvider):
    def __init__(self, docs: dict[str, Document], manifest: FixtureManifest) -> None:
        self.manifest = manifest
        self.by_repo_path: dict[tuple[str, str], Document] = {
            (doc.repo, doc.path): doc for doc in docs.values()
        }
        self.repo_commit: dict[str, str] = {}
        for repo in manifest.repos:
            self.repo_commit[repo.name] = repo.commit

    def resolve_local(self, from_doc: Document, path: str) -> Document | None:
        return self.by_repo_path.get((from_doc.repo, path.lstrip("/")))

    def resolve_project(self, project: str, ref: str | None, path: str) -> Document | None:
        info = self.manifest.project_map.get(project)
        if info is None:
            return None
        commit = info.get("commit")
        if ref is not None:
            commit = (info.get("tags") or {}).get(ref, commit if ref == commit else None)
        if commit is None:
            return None
        return self.by_repo_path.get((project, path.lstrip("/")))

    def resolve_remote(self, url: str) -> Document | None:
        return None


def load_text_docs(raw_dir: Path) -> dict[str, Document]:
    docs: dict[str, Document] = {}
    for path in sorted(raw_dir.glob("*.md")):
        doc_id = _doc_id("fixture-text", "v1", path.name)
        docs[doc_id] = Document(
            doc_id=doc_id,
            repo="fixture-text",
            commit="v1",
            path=path.name,
            text=_read_text(path),
        )
    for doc in docs.values():
        validate_document(doc)
    return docs


def _enrich_chunks(chunks: list, docs: dict[str, Document]) -> list:
    enriched = []
    for chunk in chunks:
        doc = docs[chunk.doc_id]
        meta = dict(chunk.meta)
        meta["repo"] = doc.repo
        meta["path"] = doc.path
        enriched.append(
            type(chunk)(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                text=chunk.text,
                meta=meta,
            )
        )
    for chunk in enriched:
        validate_chunk(chunk)
    return enriched


def _write_graph_parquet(path: Path, graph: BuiltGraph) -> None:
    rows: list[dict[str, Any]] = []
    for node in graph.nodes:
        rows.append(
            {
                "record_type": "node",
                "id": node.id,
                "kind": node.kind,
                "name": node.name,
                "doc_id": node.source.get("doc_id"),
                "start_line": int(node.source.get("start_line", 0)),
                "end_line": int(node.source.get("end_line", 0)),
                "src": None,
                "dst": None,
                "meta_json": json.dumps(node.meta, sort_keys=True),
            }
        )
    for edge in graph.edges:
        rows.append(
            {
                "record_type": "edge",
                "id": None,
                "kind": edge.kind,
                "name": None,
                "doc_id": edge.source.get("doc_id"),
                "start_line": int(edge.source.get("start_line", 0)),
                "end_line": int(edge.source.get("end_line", 0)),
                "src": edge.src,
                "dst": edge.dst,
                "meta_json": json.dumps(edge.meta, sort_keys=True),
            }
        )
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("record_type", pa.string()),
                ("id", pa.string()),
                ("kind", pa.string()),
                ("name", pa.string()),
                ("doc_id", pa.string()),
                ("start_line", pa.int64()),
                ("end_line", pa.int64()),
                ("src", pa.string()),
                ("dst", pa.string()),
                ("meta_json", pa.string()),
            ]
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _write_graph(path: Path, graph: BuiltGraph) -> None:
    path.write_text(
        json.dumps(graph.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _measure_flat_cost(chunks: list, embedder: Embedder) -> tuple[IndexCost, int]:
    start = time.perf_counter()
    index = FlatIndex(chunks, embedder)
    seconds = time.perf_counter() - start
    return IndexCost(seconds=seconds, tokens=index.index_cost_tokens), len(index.chunks)


def _measure_bm25_cost(chunks: list) -> tuple[IndexCost, int]:
    start = time.perf_counter()
    index = BM25Index(chunks)
    seconds = time.perf_counter() - start
    return IndexCost(seconds=seconds, tokens=0), len(index.chunks)


def _unresolved_as_dicts(items: Iterable[Any]) -> list[dict[str, Any]]:
    result = []
    for item in items:
        if isinstance(item, dict):
            result.append(item)
        else:
            result.append(
                {
                    "kind": item.spec.kind,
                    "doc_id": item.doc_id,
                    "target": item.spec.target,
                    "line": item.spec.line,
                    "reason": item.reason,
                }
            )
    return result


def build_ci(
    spec: CorpusSpec,
    out_dir: Path,
    embedder: Embedder,
    graph_config: dict[str, Any],
) -> dict[str, Any]:
    docs, manifest = load_ci_docs(spec.raw)
    parsed = parse_repo(docs.values())
    provider = FixtureIncludeProvider(docs, manifest)
    include_edges, unresolved = resolve_includes(docs, parsed, provider)
    hard_unresolved = [
        item
        for item in unresolved
        if item.spec.kind in {"local", "project"} and item.spec.kind != "remote"
    ]
    if hard_unresolved:
        details = "\n".join(
            f"  {item.doc_id}:{item.spec.line} {item.reason}" for item in hard_unresolved[:20]
        )
        raise BuildError(f"{spec.name}: unresolved local/project includes:\n{details}")
    extends = resolve_extends(parsed)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "docs.jsonl", (doc.to_dict() for doc in docs.values()))
    queries = read_queries(spec.raw / "queries.jsonl")
    for query in queries:
        validate_query(query, docs.values())
    write_jsonl(out_dir / "queries.jsonl", (query.to_dict() for query in queries))

    provenance_rows = []
    for job_name, mapping in sorted(extends.provenance.items()):
        for key, ref in sorted(mapping.items()):
            provenance_rows.append(
                {
                    "job": job_name,
                    "key": key,
                    "doc_id": ref.doc_id,
                    "line": ref.line,
                }
            )
    write_jsonl(out_dir / "provenance.jsonl", provenance_rows)
    write_jsonl(
        out_dir / "include_unresolved.jsonl",
        _unresolved_as_dicts(unresolved),
    )

    chunk_summary: dict[str, int] = {}
    chunk_map: dict[str, list] = {}
    for chunker_name in spec.chunkers:
        chunker: Chunker = chunker_from_name(chunker_name)
        chunks = _enrich_chunks(chunk_documents(docs.values(), chunker, parsed), docs)
        chunk_map[chunker_name] = chunks
        chunk_summary[chunker_name] = len(chunks)
        write_jsonl(out_dir / f"chunks_{chunker_name}.jsonl", (c.to_dict() for c in chunks))
    for query in queries:
        for chunker_name, chunks in chunk_map.items():
            if not spans_to_chunk_ids(query.gold_spans, chunks):
                raise BuildError(
                    f"{spec.name}: {query.qid} gold spans map to zero chunks under {chunker_name}"
                )
    if spec.main_chunker not in chunk_map:
        raise BuildError(f"{spec.name}: main_chunker {spec.main_chunker!r} not built")
    write_jsonl(
        out_dir / "chunks.jsonl",
        (chunk.to_dict() for chunk in chunk_map[spec.main_chunker]),
    )

    exact_started = time.perf_counter()
    exact = build_exact_graph(
        docs,
        parsed,
        extends,
        include_edges,
        unresolved_includes=_unresolved_as_dicts(unresolved),
    )
    exact_seconds = time.perf_counter() - exact_started
    graph_configs = {
        variant: GraphConfig(
            variant=variant,
            semantic_threshold=float(graph_config.get("semantic_threshold", 0.55)),
            semantic_top_k=int(graph_config.get("semantic_top_k", 3)),
            llm_concept_edges=bool(graph_config.get("llm_concept_edges", False)),
        )
        for variant in spec.graph_variants
    }

    graphs: dict[str, BuiltGraph] = {}
    graph_costs: dict[str, dict[str, Any]] = {}
    for variant in spec.graph_variants:
        started = time.perf_counter()
        if variant == "exact":
            graph = exact
        elif variant == "augmented":
            graph = augment_graph(exact, docs, parsed, embedder, graph_configs[variant])
        else:
            raise BuildError(f"unknown graph variant {variant!r}")
        elapsed = exact_seconds + (time.perf_counter() - started)
        graph_costs[variant] = {
            "seconds": elapsed,
            "tokens": graph.index_cost_tokens,
            "stats": graph.stats,
        }
        graphs[variant] = graph
        _write_graph(out_dir / f"graph_{variant}.json", graph)
        _write_graph_parquet(out_dir / f"graph_{variant}.parquet", graph)

    flat_costs: dict[str, dict[str, Any]] = {}
    bm25_costs: dict[str, dict[str, Any]] = {}
    for chunker_name, chunks in chunk_map.items():
        cost, count = _measure_flat_cost(chunks, embedder)
        flat_costs[chunker_name] = {
            "seconds": cost.seconds,
            "tokens": cost.tokens,
            "chunks": count,
        }
        bm25_cost, bm25_count = _measure_bm25_cost(chunks)
        bm25_costs[chunker_name] = {
            "seconds": bm25_cost.seconds,
            "tokens": 0,
            "chunks": bm25_count,
        }

    summary = {
        "corpus": spec.name,
        "kind": spec.kind,
        "docs": len(docs),
        "queries": len(queries),
        "chunkers": chunk_summary,
        "graphs": {
            variant: {
                "nodes": graph.stats["node_count"],
                "edges": graph.stats["edge_count"],
                "stats": graph.stats,
            }
            for variant, graph in graphs.items()
        },
        "include_edges": len(include_edges),
        "include_unresolved": len(unresolved),
        "extends_edges": len(extends.edges),
        "extends_unresolved": len(extends.unresolved),
        "index_cost": {"graphs": graph_costs, "flat": flat_costs, "bm25": bm25_costs},
    }
    (out_dir / "dataset.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_text(
    spec: CorpusSpec,
    out_dir: Path,
    embedder: Embedder,
    graph_config: dict[str, Any],
) -> dict[str, Any]:
    docs = load_text_docs(spec.raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "docs.jsonl", (doc.to_dict() for doc in docs.values()))
    queries = read_queries(spec.raw / "queries.jsonl")
    for query in queries:
        validate_query(query, docs.values())
    write_jsonl(out_dir / "queries.jsonl", (query.to_dict() for query in queries))

    chunk_summary: dict[str, int] = {}
    chunk_map: dict[str, list] = {}
    for chunker_name in spec.chunkers:
        if chunker_name != "line_window":
            raise BuildError(f"{spec.name}: text corpus only supports line_window")
        chunker = chunker_from_name(chunker_name)
        chunks = _enrich_chunks(chunk_documents(docs.values(), chunker, None), docs)
        chunk_map[chunker_name] = chunks
        chunk_summary[chunker_name] = len(chunks)
        write_jsonl(out_dir / f"chunks_{chunker_name}.jsonl", (c.to_dict() for c in chunks))
    for query in queries:
        for chunker_name, chunks in chunk_map.items():
            if not spans_to_chunk_ids(query.gold_spans, chunks):
                raise BuildError(
                    f"{spec.name}: {query.qid} gold spans map to zero chunks under {chunker_name}"
                )
    write_jsonl(
        out_dir / "chunks.jsonl",
        (chunk.to_dict() for chunk in chunk_map[spec.main_chunker]),
    )

    graphs: dict[str, BuiltGraph] = {}
    graph_costs: dict[str, dict[str, Any]] = {}
    threshold = float(graph_config.get("semantic_threshold", 0.55))
    top_k = int(graph_config.get("semantic_top_k", 3))
    for variant in spec.graph_variants:
        started = time.perf_counter()
        graph = build_text_graph(
            docs,
            variant=variant,
            embedder=embedder,
            semantic_threshold=threshold,
            semantic_top_k=top_k,
        )
        elapsed = time.perf_counter() - started
        graph_costs[variant] = {
            "seconds": elapsed,
            "tokens": graph.index_cost_tokens,
            "stats": graph.stats,
        }
        graphs[variant] = graph
        _write_graph(out_dir / f"graph_{variant}.json", graph)
        _write_graph_parquet(out_dir / f"graph_{variant}.parquet", graph)

    flat_costs: dict[str, dict[str, Any]] = {}
    bm25_costs: dict[str, dict[str, Any]] = {}
    for chunker_name, chunks in chunk_map.items():
        cost, count = _measure_flat_cost(chunks, embedder)
        flat_costs[chunker_name] = {
            "seconds": cost.seconds,
            "tokens": cost.tokens,
            "chunks": count,
        }
        bm25_cost, bm25_count = _measure_bm25_cost(chunks)
        bm25_costs[chunker_name] = {
            "seconds": bm25_cost.seconds,
            "tokens": 0,
            "chunks": bm25_count,
        }

    summary = {
        "corpus": spec.name,
        "kind": spec.kind,
        "docs": len(docs),
        "queries": len(queries),
        "chunkers": chunk_summary,
        "graphs": {
            variant: {
                "nodes": graph.stats["node_count"],
                "edges": graph.stats["edge_count"],
                "stats": graph.stats,
            }
            for variant, graph in graphs.items()
        },
        "index_cost": {"graphs": graph_costs, "flat": flat_costs, "bm25": bm25_costs},
    }
    (out_dir / "dataset.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_corpus(name: str, config: dict[str, Any]) -> dict[str, Any]:
    corpus_config = config["corpora"][name]
    spec = CorpusSpec(
        name=name,
        kind=corpus_config["kind"],
        raw=Path(corpus_config["raw"]),
        chunkers=tuple(corpus_config["chunkers"]),
        main_chunker=corpus_config["main_chunker"],
        graph_variants=tuple(corpus_config["graph_variants"]),
        arm_graph_variant=corpus_config.get("arm_graph_variant", "exact"),
    )
    processed_root = Path(config.get("paths", {}).get("processed", "data/processed"))
    out_dir = processed_root / name
    embedding_config = config.get("embedding", {"kind": "fixture"})
    graph_config = config.get("graph", {})
    embedder = embedder_from_config(embedding_config)
    if spec.kind == "ci":
        return build_ci(spec, out_dir, embedder, graph_config)
    if spec.kind == "text":
        return build_text(spec, out_dir, embedder, graph_config)
    if spec.kind == "multihop_rag":
        from corpus.loaders.multihop_rag import load_multihop_rag

        load_multihop_rag(spec.raw)
    if spec.kind == "graphrag_bench":
        from corpus.loaders.graphrag_bench import load_graphrag_bench

        load_graphrag_bench(spec.raw)
    raise BuildError(f"{name}: unknown corpus kind {spec.kind!r}")


def build_all(config_path: Path) -> list[dict[str, Any]]:
    config = load_config(config_path)
    summaries = []
    for name in config["corpora"]:
        summary = build_corpus(name, config)
        summaries.append(summary)
        print(
            f"built {name}: docs={summary['docs']} queries={summary['queries']} "
            f"chunkers={summary['chunkers']} graphs="
            f"{ {k: v['edges'] for k, v in summary['graphs'].items()} }"
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    args = parser.parse_args(argv)
    build_all(args.config)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
