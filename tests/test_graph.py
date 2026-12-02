from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


def test_graph_variants_are_both_written_and_density_is_reported(processed_root: Path) -> None:
    corpus_dir = processed_root / "fixture_ci"
    exact = json.loads((corpus_dir / "graph_exact.json").read_text(encoding="utf-8"))
    augmented = json.loads((corpus_dir / "graph_augmented.json").read_text(encoding="utf-8"))
    assert exact["variant"] == "exact"
    assert augmented["variant"] == "augmented"
    assert exact["stats"]["edge_count"] < augmented["stats"]["edge_count"]
    assert "semantic_similar" not in exact["stats"]["edge_kinds"]
    assert augmented["stats"]["edge_kinds"]["semantic_similar"] > 0
    for graph in (exact, augmented):
        stats = graph["stats"]
        assert {"node_count", "edge_count", "mean_degree", "clustering_coefficient"} <= set(stats)
        assert graph["nodes"]
        assert graph["edges"]
        for node in graph["nodes"]:
            assert {"id", "kind", "name", "source", "meta"} == set(node)
            assert {"doc_id", "start_line", "end_line"} == set(node["source"])
        for edge in graph["edges"]:
            assert {"src", "dst", "kind", "source", "meta"} == set(edge)


def test_graph_parquet_has_nodes_and_edges(processed_root: Path) -> None:
    table = pq.read_table(processed_root / "fixture_ci" / "graph_exact.parquet")
    assert table.num_rows > 0
    rows = table.to_pylist()
    assert {row["record_type"] for row in rows} == {"node", "edge"}
    assert {
        "record_type",
        "id",
        "kind",
        "name",
        "doc_id",
        "start_line",
        "end_line",
        "src",
        "dst",
        "meta_json",
    } == set(table.column_names)
