"""Build the typed CI graph.

``exact`` uses only relations the resolver can prove from the YAML.
``augmented`` adds cosine ``semantic_similar`` edges between job texts (and
optionally LLM-inferred concept edges, which are a loud stub until the full
run).  The two variants share node construction and differ only in the extra
edge pass, so a comparison between them is a comparison of density, not of a
different parser.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from contracts.schemas import Document, Edge, Node
from corpus.parse_yaml import (
    ExtendsResolution,
    IncludeEdge,
    ParsedBlock,
    ParsedFile,
    artifact_node_id,
    block_node_id,
    file_node_id,
    stage_node_id,
    trigger_node_id,
    variable_node_id,
)
from index.embedder import Embedder, l2_normalize


class ConceptEdgeGenerator(Protocol):
    def generate(self, jobs: Sequence[tuple[str, str]]) -> list[tuple[str, str, float]]: ...


class LLMConceptEdges:
    """Stub for optional LLM-inferred 'related concept' edges.

    It fails at construction rather than returning an empty list, because an
    empty list would make the augmented variant silently equal to exact.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "LLM-inferred concept edges are not implemented. Set "
            "graph.augmented.llm_concept_edges=false, or implement the "
            "ConceptEdgeGenerator protocol before enabling them."
        )


@dataclass(frozen=True)
class GraphConfig:
    variant: str = "exact"
    semantic_threshold: float = 0.55
    semantic_top_k: int = 3
    llm_concept_edges: bool = False

    def __post_init__(self) -> None:
        if self.variant not in {"exact", "augmented"}:
            raise ValueError(f"unknown graph variant {self.variant!r}")
        if not 0.0 <= self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be in [0, 1]")
        if self.semantic_top_k < 1:
            raise ValueError("semantic_top_k must be >= 1")


@dataclass
class BuiltGraph:
    variant: str
    nodes: list[Node]
    edges: list[Edge]
    stats: dict[str, Any]
    index_cost_tokens: int = 0
    unresolved: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "stats": self.stats,
            "index_cost_tokens": self.index_cost_tokens,
            "unresolved": self.unresolved,
        }


def _source(doc_id: str, line: int, parsed: dict[str, ParsedFile]) -> dict[str, Any]:
    n_lines = parsed[doc_id].n_lines if doc_id in parsed else 1
    line = max(1, min(int(line), max(n_lines, 1)))
    return {"doc_id": doc_id, "start_line": line, "end_line": line}


def _block_source(doc_id: str, block: ParsedBlock) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "start_line": block.start_line,
        "end_line": block.end_line,
    }


def _add_node(nodes: dict[str, Node], node: Node) -> None:
    existing = nodes.get(node.id)
    if existing is None:
        nodes[node.id] = node


def _add_edge(edges: dict[tuple[str, str, str], Edge], edge: Edge) -> None:
    key = (edge.src, edge.dst, edge.kind)
    if key not in edges:
        edges[key] = edge


def _job_lookup(parsed: dict[str, ParsedFile]) -> dict[str, tuple[str, ParsedBlock]]:
    lookup: dict[str, tuple[str, ParsedBlock]] = {}
    for doc_id in sorted(parsed):
        for block in parsed[doc_id].jobs:
            lookup[block.name] = (doc_id, block)
    return lookup


def _node_for_job(name: str, lookup: dict[str, tuple[str, ParsedBlock]]) -> str | None:
    item = lookup.get(name)
    if item is None:
        return None
    doc_id, block = item
    return block_node_id(doc_id, block)


def _needs_items(value: Any) -> list[tuple[str, str | None, bool]]:
    items: list[tuple[str, str | None, bool]] = []
    if not isinstance(value, list):
        return items
    for item in value:
        if isinstance(item, str):
            items.append((item, None, False))
        elif isinstance(item, dict):
            name = item.get("job") or item.get("pipeline") or item.get("project")
            if name is not None:
                items.append(
                    (
                        str(name),
                        str(item["project"]) if item.get("project") else None,
                        bool(item.get("artifacts", False)),
                    )
                )
    return items


def build_exact_graph(
    docs: dict[str, Document],
    parsed: dict[str, ParsedFile],
    extends: ExtendsResolution,
    include_edges: Iterable[IncludeEdge],
    *,
    unresolved_includes: Iterable[dict[str, Any]] = (),
) -> BuiltGraph:
    nodes: dict[str, Node] = {}
    edges: dict[tuple[str, str, str], Edge] = {}
    unresolved: list[dict[str, Any]] = list(unresolved_includes)
    job_lookup = _job_lookup(parsed)

    # File nodes are useful in include chains and carry the include block span.
    for doc_id, doc in docs.items():
        n_lines = max(1, len(doc.text.splitlines()))
        nodes[file_node_id(doc_id)] = Node(
            id=file_node_id(doc_id),
            kind="file",
            name=doc.path,
            source={"doc_id": doc_id, "start_line": 1, "end_line": n_lines},
            meta={"repo": doc.repo, "commit": doc.commit, "path": doc.path},
        )

    # Jobs and templates.
    for doc_id in sorted(parsed):
        for block in parsed[doc_id].blocks:
            if block.kind not in {"job", "template"}:
                continue
            node_id = block_node_id(doc_id, block)
            nodes[node_id] = Node(
                id=node_id,
                kind=block.kind,
                name=block.name,
                source=_block_source(doc_id, block),
                meta={
                    "repo": parsed[doc_id].repo,
                    "path": parsed[doc_id].path,
                    "stage": block.stage,
                },
            )

    # Include edges: file -> file.
    for include_edge in include_edges:
        _add_edge(
            edges,
            Edge(
                src=file_node_id(include_edge.src_doc_id),
                dst=file_node_id(include_edge.dst_doc_id),
                kind="include",
                source=_source(include_edge.src_doc_id, include_edge.line, parsed),
                meta={
                    "include_kind": include_edge.kind,
                    "target": include_edge.spec.target,
                    "ref": include_edge.spec.ref,
                },
            ),
        )

    # Extends edges.
    for extends_edge in extends.edges:
        _add_edge(
            edges,
            Edge(
                src=extends_edge.src_node,
                dst=extends_edge.dst_node,
                kind="extends",
                source=_source(extends_edge.doc_id, extends_edge.line, parsed),
            ),
        )

    # Global stages and variables.
    for doc_id in sorted(parsed):
        for stage_name, line in parsed[doc_id].stages:
            stage_id = stage_node_id(stage_name)
            _add_node(
                nodes,
                Node(
                    id=stage_id,
                    kind="stage",
                    name=stage_name,
                    source=_source(doc_id, line, parsed),
                    meta={"defined_in": doc_id},
                ),
            )
        for variable_name, line in parsed[doc_id].global_variables:
            variable_id = variable_node_id(variable_name)
            _add_node(
                nodes,
                Node(
                    id=variable_id,
                    kind="variable",
                    name=variable_name,
                    source=_source(doc_id, line, parsed),
                    meta={"scope": "global"},
                ),
            )
            _add_edge(
                edges,
                Edge(
                    src=file_node_id(doc_id),
                    dst=variable_id,
                    kind="variable",
                    source=_source(doc_id, line, parsed),
                    meta={"scope": "global"},
                ),
            )

    for doc_id in sorted(parsed):
        for block in parsed[doc_id].jobs:
            node_id = block_node_id(doc_id, block)
            config = extends.merged.get(block.name, block.data)
            provenance = extends.provenance.get(block.name, {})

            # References are syntactic tags; their path starts at the target.
            for occurrence in block.references:
                target = occurrence.target
                if not target:
                    continue
                target_node = _node_for_job(target, job_lookup)
                if target_node is None:
                    unresolved.append(
                        {
                            "kind": "reference",
                            "doc_id": doc_id,
                            "source": block.name,
                            "target": target,
                            "line": occurrence.line,
                        }
                    )
                    continue
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=target_node,
                        kind="reference",
                        source=_source(doc_id, occurrence.line, parsed),
                        meta={"path": list(occurrence.path)},
                    ),
                )

            # Direct and inherited needs/dependencies.
            needs_value = config.get("needs") if isinstance(config, dict) else None
            needs_ref = provenance.get("needs") if isinstance(config, dict) else None
            needs_line = needs_ref.line if needs_ref else (block.needs_line or block.start_line)
            for need_name, need_project, uses_artifacts in _needs_items(needs_value):
                target_node = _node_for_job(need_name, job_lookup)
                if target_node is None:
                    target_node = f"job:external:{need_project or 'unknown'}:{need_name}"
                    _add_node(
                        nodes,
                        Node(
                            id=target_node,
                            kind="job",
                            name=need_name,
                            source=_source(doc_id, needs_line, parsed),
                            meta={"external": True, "project": need_project},
                        ),
                    )
                needs_source = (
                    _source(needs_ref.doc_id, needs_ref.line, parsed)
                    if needs_ref is not None
                    else _source(doc_id, needs_line, parsed)
                )
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=target_node,
                        kind="needs",
                        source=needs_source,
                        meta={
                            "inherited": needs_ref is not None and needs_ref.doc_id != doc_id,
                            "artifacts": uses_artifacts,
                        },
                    ),
                )

            dependencies = block.dependencies
            dependencies_value = config.get("dependencies") if isinstance(config, dict) else None
            if dependencies_value:
                dependencies = tuple(str(part) for part in dependencies_value)
            dependencies_ref = provenance.get("dependencies") if isinstance(config, dict) else None
            dependencies_line = (
                dependencies_ref.line
                if dependencies_ref
                else (block.dependencies_line or block.start_line)
            )
            for dependency in dependencies:
                target_node = _node_for_job(dependency, job_lookup)
                if target_node is None:
                    continue
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=target_node,
                        kind="needs",
                        source=_source(doc_id, dependencies_line, parsed),
                        meta={"relation": "dependencies"},
                    ),
                )

            stage_name = None
            stage_ref = provenance.get("stage") if isinstance(config, dict) else None
            if isinstance(config, dict) and config.get("stage") is not None:
                stage_name = str(config["stage"])
            if stage_name:
                stage_line = stage_ref.line if stage_ref else (block.stage_line or block.start_line)
                stage_source = (
                    _source(stage_ref.doc_id, stage_line, parsed)
                    if stage_ref is not None
                    else _source(doc_id, stage_line, parsed)
                )
                stage_id = stage_node_id(stage_name)
                _add_node(
                    nodes,
                    Node(
                        id=stage_id,
                        kind="stage",
                        name=stage_name,
                        source=stage_source,
                        meta={"defined_in": doc_id},
                    ),
                )
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=stage_id,
                        kind="stage",
                        source=stage_source,
                    ),
                )

            # Job-local variables (global ones already have file -> variable edges).
            local_variables = block.variables
            variables_ref = provenance.get("variables") if isinstance(config, dict) else None
            if isinstance(config, dict) and isinstance(config.get("variables"), dict):
                local_variables = tuple(
                    (str(name), block.key_lines.get("variables", block.start_line))
                    for name in config["variables"]
                )
            for variable_name, line in local_variables:
                variable_ref = provenance.get(f"variables.{variable_name}", variables_ref)
                variable_doc_id = variable_ref.doc_id if variable_ref is not None else doc_id
                variable_line = variable_ref.line if variable_ref is not None else line
                variable_id = variable_node_id(variable_name)
                _add_node(
                    nodes,
                    Node(
                        id=variable_id,
                        kind="variable",
                        name=variable_name,
                        source=_source(variable_doc_id, variable_line, parsed),
                        meta={"scope": "job"},
                    ),
                )
                variables_source = _source(variable_doc_id, variable_line, parsed)
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=variable_id,
                        kind="variable",
                        source=variables_source,
                        meta={"scope": "job"},
                    ),
                )

            artifacts_value = config.get("artifacts") if isinstance(config, dict) else None
            if artifacts_value is not None:
                artifacts_ref = provenance.get("artifacts")
                artifacts_line = (
                    artifacts_ref.line
                    if artifacts_ref
                    else (block.artifacts_line or block.start_line)
                )
                artifact_name = block.name
                if isinstance(artifacts_value, dict):
                    artifact_name = str(artifacts_value.get("name") or block.name)
                artifact_id = artifact_node_id(doc_id, artifact_name)
                artifacts_source = (
                    _source(artifacts_ref.doc_id, artifacts_line, parsed)
                    if artifacts_ref is not None
                    else _source(doc_id, artifacts_line, parsed)
                )
                _add_node(
                    nodes,
                    Node(
                        id=artifact_id,
                        kind="artifact",
                        name=artifact_name,
                        source=artifacts_source,
                        meta={"producer": block.name},
                    ),
                )
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=artifact_id,
                        kind="artifact",
                        source=artifacts_source,
                    ),
                )

            trigger_name = block.trigger
            if trigger_name:
                trigger_id = trigger_node_id(doc_id, trigger_name)
                _add_node(
                    nodes,
                    Node(
                        id=trigger_id,
                        kind="trigger",
                        name=trigger_name,
                        source=_source(doc_id, block.trigger_line or block.start_line, parsed),
                    ),
                )
                _add_edge(
                    edges,
                    Edge(
                        src=node_id,
                        dst=trigger_id,
                        kind="trigger",
                        source=_source(doc_id, block.trigger_line or block.start_line, parsed),
                    ),
                )

    nodes_list = sorted(nodes.values(), key=lambda node: node.id)
    edges_list = sorted(edges.values(), key=lambda edge: (edge.src, edge.kind, edge.dst))
    stats = graph_stats(nodes_list, edges_list)
    return BuiltGraph(
        variant="exact",
        nodes=nodes_list,
        edges=edges_list,
        stats=stats,
        unresolved=unresolved,
    )


def graph_stats(nodes: Sequence[Node], edges: Sequence[Edge]) -> dict[str, Any]:
    adjacency: dict[str, set[str]] = {node.id: set() for node in nodes}
    for edge in edges:
        adjacency.setdefault(edge.src, set()).add(edge.dst)
        adjacency.setdefault(edge.dst, set()).add(edge.src)
    degrees = [len(neighbours) for neighbours in adjacency.values()]
    mean_degree = sum(degrees) / len(degrees) if degrees else 0.0
    clustering: list[float] = []
    for _node_id, neighbours in adjacency.items():
        degree = len(neighbours)
        if degree < 2:
            continue
        links = 0
        neighbour_list = sorted(neighbours)
        for i, left in enumerate(neighbour_list):
            for right in neighbour_list[i + 1 :]:
                if right in adjacency.get(left, set()):
                    links += 1
        clustering.append(2.0 * links / (degree * (degree - 1)))
    counts = Counter(edge.kind for edge in edges)
    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "mean_degree": round(mean_degree, 6),
        "clustering_coefficient": round(sum(clustering) / len(clustering), 6)
        if clustering
        else 0.0,
        "edge_kinds": dict(sorted(counts.items())),
    }


def augment_graph(
    graph: BuiltGraph,
    docs: dict[str, Document],
    parsed: dict[str, ParsedFile],
    embedder: Embedder,
    config: GraphConfig,
) -> BuiltGraph:
    if config.variant != "augmented":
        return graph
    if config.llm_concept_edges:
        # Constructor raises; the call is kept here to make the wiring obvious.
        LLMConceptEdges()

    job_nodes: list[Node] = [node for node in graph.nodes if node.kind in {"job", "template"}]
    job_nodes = [node for node in job_nodes if not node.meta.get("external")]
    if len(job_nodes) < 2:
        return BuiltGraph(
            variant="augmented",
            nodes=graph.nodes,
            edges=graph.edges,
            stats=graph_stats(graph.nodes, graph.edges),
            index_cost_tokens=graph.index_cost_tokens,
            unresolved=graph.unresolved,
        )
    texts = []
    for node in job_nodes:
        doc = docs[node.source["doc_id"]]
        lines = doc.text.splitlines()
        text = "\n".join(lines[node.source["start_line"] - 1 : node.source["end_line"]])
        texts.append(text)
    before_tokens = embedder.tokens_used()
    vectors = l2_normalize(embedder.embed(texts))
    embed_tokens = embedder.tokens_used() - before_tokens
    similarity = vectors @ vectors.T
    edges = dict(((edge.src, edge.dst, edge.kind), edge) for edge in graph.edges)
    for i, node in enumerate(job_nodes):
        order = np.argsort(-similarity[i])
        added = 0
        for j in order:
            if int(j) == i:
                continue
            score = float(similarity[i, int(j)])
            if score < config.semantic_threshold:
                break
            other = job_nodes[int(j)]
            edge = Edge(
                src=node.id,
                dst=other.id,
                kind="semantic_similar",
                source={
                    "doc_id": node.source["doc_id"],
                    "start_line": node.source["start_line"],
                    "end_line": node.source["start_line"],
                },
                meta={"score": round(score, 6), "threshold": config.semantic_threshold},
            )
            edges[(edge.src, edge.dst, edge.kind)] = edge
            added += 1
            if added >= config.semantic_top_k:
                break
    edges_list = sorted(edges.values(), key=lambda edge: (edge.src, edge.kind, edge.dst))
    return BuiltGraph(
        variant="augmented",
        nodes=graph.nodes,
        edges=edges_list,
        stats=graph_stats(graph.nodes, edges_list),
        index_cost_tokens=graph.index_cost_tokens + embed_tokens,
        unresolved=graph.unresolved,
    )


def build_text_graph(
    docs: dict[str, Document],
    *,
    variant: str,
    embedder: Embedder | None = None,
    semantic_threshold: float = 0.55,
    semantic_top_k: int = 3,
) -> BuiltGraph:
    nodes = []
    for doc_id, doc in docs.items():
        n_lines = max(1, len(doc.text.splitlines()))
        nodes.append(
            Node(
                id=f"doc:{doc_id}",
                kind="doc",
                name=doc.path,
                source={"doc_id": doc_id, "start_line": 1, "end_line": n_lines},
                meta={"repo": doc.repo, "path": doc.path},
            )
        )
    nodes.sort(key=lambda node: node.id)
    edges: list[Edge] = []
    index_cost_tokens = 0
    if variant == "augmented" and embedder is not None and len(nodes) > 1:
        before_tokens = embedder.tokens_used()
        vectors = l2_normalize(embedder.embed([docs[node.source["doc_id"]].text for node in nodes]))
        index_cost_tokens = embedder.tokens_used() - before_tokens
        similarity = vectors @ vectors.T
        for i, node in enumerate(nodes):
            order = np.argsort(-similarity[i])
            added = 0
            for j in order:
                if int(j) == i:
                    continue
                score = float(similarity[i, int(j)])
                if score < semantic_threshold:
                    break
                other = nodes[int(j)]
                edges.append(
                    Edge(
                        src=node.id,
                        dst=other.id,
                        kind="semantic_similar",
                        source={
                            "doc_id": node.source["doc_id"],
                            "start_line": 1,
                            "end_line": 1,
                        },
                        meta={"score": round(score, 6), "threshold": semantic_threshold},
                    )
                )
                added += 1
                if added >= semantic_top_k:
                    break
    edges.sort(key=lambda edge: (edge.src, edge.kind, edge.dst))
    return BuiltGraph(
        variant=variant,
        nodes=nodes,
        edges=edges,
        stats=graph_stats(nodes, edges),
        index_cost_tokens=index_cost_tokens,
    )
