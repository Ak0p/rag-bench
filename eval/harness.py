"""Run the arm grid against processed artefacts and write one Parquet row per run.

The harness is the only place that knows both gold spans and arm output.  It
maps gold spans to chunk IDs *after* the arm has finished, so no retriever can
see the gold set.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from arms.loop import AgentLoop, ArmRun, StructuredRunner
from contracts.schemas import Query
from contracts.span_to_chunk import spans_to_chunk_ids
from contracts.validate import validate_result_row
from eval.metrics import exact_match, f1_score, mrr, ndcg_at_k, recall_at_budget, recall_at_k
from index.embedder import embedder_from_config
from server.mcp_server import MCPServer, ProcessedCorpus, load_processed
from server.mocks import ScriptedLLM
from server.tools import LocalToolSurface


class HarnessError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArmConfig:
    name: str
    tools: tuple[str, ...]
    max_tool_calls: int
    retriever: str = "vector"
    graph_variant: str | None = None
    structured: bool = False


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise HarnessError(f"{path}: config must be a mapping")
    return config


def _arm_configs(config: dict[str, Any]) -> dict[str, ArmConfig]:
    arms: dict[str, ArmConfig] = {}
    for name, raw in config["arms"].items():
        arms[name] = ArmConfig(
            name=name,
            tools=tuple(raw["tools"]),
            max_tool_calls=int(raw["max_tool_calls"]),
            retriever=str(raw.get("retriever", "vector")),
            graph_variant=raw.get("graph_variant"),
            structured=bool(raw.get("structured", False)),
        )
    return arms


def _strip_cited(answer: str) -> str:
    return re.sub(r"CITED:.*$", "", answer, flags=re.IGNORECASE | re.MULTILINE).strip()


def _gold_ids(query: Query, chunks: list, chunker: str) -> set[str]:
    gold = spans_to_chunk_ids(query.gold_spans, chunks)
    if not gold:
        raise HarnessError(
            f"{query.qid}: gold spans mapped to zero chunks under chunker {chunker!r}"
        )
    return gold


def _index_cost(
    dataset: dict[str, Any], arm: str, chunker: str, graph_variant: str
) -> tuple[int, float]:
    costs = dataset.get("index_cost", {})
    flat = costs.get("flat", {}).get(chunker, {})
    bm25 = costs.get("bm25", {}).get(chunker, {})
    graphs = costs.get("graphs", {})
    if arm == "bm25":
        return int(bm25.get("tokens", 0)), float(bm25.get("seconds", 0.0))
    if arm in {"a", "b"}:
        return int(flat.get("tokens", 0)), float(flat.get("seconds", 0.0))
    if arm in {"c", "d", "s"}:
        graph = graphs.get(graph_variant, {})
        return int(graph.get("tokens", 0)), float(graph.get("seconds", 0.0))
    return 0, 0.0


def _surface_for(
    corpus: ProcessedCorpus,
    *,
    chunker: str,
    arm: ArmConfig,
    graph_variant: str,
    embedder,
    context_budget_tokens: int,
) -> LocalToolSurface:
    retriever = "lexical" if arm.name == "bm25" else "vector"
    server = MCPServer(
        corpus,
        chunker=chunker,
        retriever=retriever,
        graph_variant=graph_variant,
        embedder=embedder,
        context_budget_tokens=context_budget_tokens,
    )
    return LocalToolSurface(server, arm.tools)


def _run_one(
    *,
    arm: ArmConfig,
    surface: LocalToolSurface,
    query: Query,
    seed: int,
    context_budget_tokens: int,
    llm: ScriptedLLM | None,
    known_names: list[str] | None,
) -> ArmRun:
    if arm.structured:
        runner = StructuredRunner(
            surface,
            max_tool_calls=arm.max_tool_calls,
            known_names=known_names or [],
        )
        return runner.run(query.qid, query.question)
    if llm is None:
        raise HarnessError(f"{arm.name}: agent arm needs an LLM")
    loop = AgentLoop(
        surface,
        llm,
        max_tool_calls=arm.max_tool_calls,
        context_budget_tokens=context_budget_tokens,
        seed=seed,
    )
    return loop.run(query.qid, query.question)


def run_corpus(
    name: str,
    config: dict[str, Any],
    *,
    processed_root: Path,
    arms: dict[str, ArmConfig],
    seeds: list[int],
) -> list[dict[str, Any]]:
    corpus_config = config["corpora"][name]
    corpus = load_processed(processed_root / name, name)
    embedder = embedder_from_config(config.get("embedding", {"kind": "fixture"}))
    context_budget_tokens = int(config.get("context_budget_tokens", 1200))
    arm_names = config.get("per_corpus_arms", {}).get(name, list(arms))
    rows: list[dict[str, Any]] = []
    chunkers = list(corpus_config["chunkers"])
    for chunker in chunkers:
        if chunker not in corpus.chunks_by_chunker:
            raise HarnessError(f"{name}: processed corpus lacks chunker {chunker!r}")
        chunks = corpus.chunks_by_chunker[chunker]
        gold_by_qid = {
            qid: _gold_ids(query, chunks, chunker) for qid, query in corpus.queries.items()
        }
        for arm_name in arm_names:
            if arm_name not in arms:
                raise HarnessError(f"{name}: arm {arm_name!r} is not in config.arms")
            arm = arms[arm_name]
            graph_variant = (
                "exact"
                if arm_name in {"bm25", "a", "b"}
                else arm.graph_variant or corpus_config.get("arm_graph_variant", "exact")
            )
            if graph_variant not in corpus.graphs:
                raise HarnessError(
                    f"{name}: graph variant {graph_variant!r} not available; "
                    f"have {sorted(corpus.graphs)}"
                )
            surface = _surface_for(
                corpus,
                chunker=chunker,
                arm=arm,
                graph_variant=graph_variant,
                embedder=embedder,
                context_budget_tokens=context_budget_tokens,
            )
            known_names = (
                sorted(
                    {
                        node.name
                        for node in surface.server.nodes
                        if node.kind in {"job", "template", "file", "variable"}
                        and not node.meta.get("external")
                    }
                )
                if arm.structured
                else None
            )
            llm = None if arm.structured else ScriptedLLM(context_budget_tokens)
            index_tokens, index_seconds = _index_cost(
                corpus.dataset, arm_name, chunker, graph_variant
            )
            for seed in seeds:
                for query in corpus.queries.values():
                    started = time.perf_counter()
                    run = _run_one(
                        arm=arm,
                        surface=surface,
                        query=query,
                        seed=seed,
                        context_budget_tokens=context_budget_tokens,
                        llm=llm,
                        known_names=known_names,
                    )
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    if run.tool_calls > arm.max_tool_calls:
                        raise HarnessError(
                            f"{name}/{arm_name}/{query.qid}: {run.tool_calls} calls > "
                            f"budget {arm.max_tool_calls}"
                        )
                    gold = gold_by_qid[query.qid]
                    retrieved = [citation.chunk_id for citation in run.citations_union]
                    cited = run.cited_chunk_ids
                    answer = _strip_cited(run.answer)
                    row = {
                        "corpus": name,
                        "arm": arm_name,
                        "qid": query.qid,
                        "seed": seed,
                        "chunker": chunker,
                        "graph_variant": graph_variant,
                        "recall@5": recall_at_k(retrieved, gold, 5),
                        "recall@10": recall_at_k(retrieved, gold, 10),
                        "recall@budget": recall_at_budget(retrieved, gold),
                        "recall_of_cited": recall_at_budget(cited, gold),
                        "mrr": mrr(retrieved, gold),
                        "ndcg": ndcg_at_k(retrieved, gold, 10),
                        "answer": answer,
                        "f1": f1_score(answer, query.answer),
                        "acc": exact_match(answer, query.answer),
                        "prompt_tokens": run.prompt_tokens,
                        "completion_tokens": run.completion_tokens,
                        "server_tokens": run.server_tokens,
                        "index_cost_tokens": index_tokens,
                        "index_cost_seconds": index_seconds,
                        "latency_ms": latency_ms,
                        "tool_calls": run.tool_calls,
                        "stop_reason": run.stop_reason,
                    }
                    validate_result_row(row)
                    rows.append(row)
    return rows


def _result_schema() -> pa.Schema:
    return pa.schema(
        [
            ("corpus", pa.string()),
            ("arm", pa.string()),
            ("qid", pa.string()),
            ("seed", pa.int64()),
            ("chunker", pa.string()),
            ("graph_variant", pa.string()),
            ("recall@5", pa.float64()),
            ("recall@10", pa.float64()),
            ("recall@budget", pa.float64()),
            ("recall_of_cited", pa.float64()),
            ("mrr", pa.float64()),
            ("ndcg", pa.float64()),
            ("answer", pa.string()),
            ("f1", pa.float64()),
            ("acc", pa.float64()),
            ("prompt_tokens", pa.int64()),
            ("completion_tokens", pa.int64()),
            ("server_tokens", pa.int64()),
            ("index_cost_tokens", pa.int64()),
            ("index_cost_seconds", pa.float64()),
            ("latency_ms", pa.float64()),
            ("tool_calls", pa.int64()),
            ("stop_reason", pa.string()),
        ]
    )


def write_results(rows: list[dict[str, Any]], path: Path) -> pa.Table:
    if not rows:
        raise HarnessError("refusing to write an empty results table")
    table = pa.Table.from_pylist(rows, schema=_result_schema())
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table


def _print_first_rows(table: pa.Table, n: int = 10) -> None:
    columns = [
        "corpus",
        "arm",
        "chunker",
        "qid",
        "seed",
        "recall@budget",
        "recall_of_cited",
        "f1",
        "tool_calls",
        "stop_reason",
    ]
    rows = table.select(columns).slice(0, n).to_pylist()
    widths = {
        column: max(len(column), *(len(str(row[column])) for row in rows)) for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("  ".join("-" * widths[column] for column in columns))
    for row in rows:
        print("  ".join(str(row[column]).ljust(widths[column]) for column in columns))


def run_config(config_path: Path) -> tuple[Path, pa.Table]:
    config = load_config(config_path)
    processed_root = Path(config.get("paths", {}).get("processed", "data/processed"))
    results_root = Path(config.get("paths", {}).get("results", "results"))
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    arms = _arm_configs(config)
    rows: list[dict[str, Any]] = []
    summaries: dict[str, int] = {}
    for name in config["corpora"]:
        corpus_rows = run_corpus(
            name,
            config,
            processed_root=processed_root,
            arms=arms,
            seeds=seeds,
        )
        rows.extend(corpus_rows)
        summaries[name] = len(corpus_rows)
        print(f"ran {name}: {len(corpus_rows)} rows")
    output = results_root / f"{config.get('name', 'run')}.parquet"
    table = write_results(rows, output)
    manifest = {
        "config": str(config_path),
        "name": config.get("name"),
        "rows": len(rows),
        "per_corpus": summaries,
        "seeds": seeds,
        "arms": list(arms),
        "context_budget_tokens": int(config.get("context_budget_tokens", 1200)),
        "output": str(output),
        "index_cost": {
            name: json.loads(
                (processed_root / name / "dataset.json").read_text(encoding="utf-8")
            ).get("index_cost", {})
            for name in config["corpora"]
        },
    }
    manifest_path = results_root / f"{config.get('name', 'run')}.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output, table


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    args = parser.parse_args(argv)
    output, table = run_config(args.config)
    print(f"\nwrote {output} ({table.num_rows} rows)")
    print("\nfirst 10 rows:")
    _print_first_rows(table, 10)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
