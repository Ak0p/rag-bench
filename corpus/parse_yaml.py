"""PyYAML front end for GitLab CI files.

The parser keeps source provenance.  Every block, include entry, stage, variable
and ``!reference`` carries the 1-based line where it starts.  The graph builder
uses those lines as edge sources, and the chunker uses the block spans as chunk
boundaries; neither is allowed to guess a line from the rendered value.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from contracts.schemas import Document

RESERVED_TOP_LEVEL = {
    "include",
    "stages",
    "variables",
    "default",
    "workflow",
    "image",
    "services",
    "before_script",
    "after_script",
    "cache",
    "spec",
}


@dataclass(frozen=True)
class Reference:
    """The value produced by a ``!reference`` tag."""

    path: tuple[str, ...]


class CILoader(yaml.SafeLoader):
    """SafeLoader that understands GitLab's ``!reference`` tag."""


def _construct_reference(loader: CILoader, node: Node) -> Reference:
    if isinstance(node, SequenceNode):
        values = loader.construct_sequence(node, deep=True)
    elif isinstance(node, ScalarNode):
        values = [loader.construct_scalar(node)]
    elif isinstance(node, MappingNode):
        values = list(loader.construct_mapping(node, deep=True).keys())
    else:  # pragma: no cover - PyYAML has no other node type here
        raise yaml.constructor.ConstructorError(
            None, None, "unsupported !reference node", node.start_mark
        )
    return Reference(tuple(str(value) for value in values))


CILoader.add_constructor("!reference", _construct_reference)


@dataclass(frozen=True)
class SourceRef:
    doc_id: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return {"doc_id": self.doc_id, "line": self.line}


@dataclass(frozen=True)
class IncludeSpec:
    kind: str  # local | project | remote | template | component
    target: str
    ref: str | None
    files: tuple[str, ...]
    line: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NeedSpec:
    name: str
    project: str | None
    line: int
    artifacts: bool = False


@dataclass(frozen=True)
class ArtifactSpec:
    name: str
    line: int
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReferenceOccurrence:
    path: tuple[str, ...]
    line: int

    @property
    def target(self) -> str | None:
        return self.path[0] if self.path else None


@dataclass(frozen=True)
class ParsedBlock:
    name: str
    kind: str  # job | template | config
    start_line: int
    end_line: int
    key_line: int
    data: Any
    extends: tuple[str, ...] = ()
    extends_line: int | None = None
    stage: str | None = None
    stage_line: int | None = None
    needs: tuple[NeedSpec, ...] = ()
    needs_line: int | None = None
    dependencies: tuple[str, ...] = ()
    dependencies_line: int | None = None
    variables: tuple[tuple[str, int], ...] = ()
    artifacts: tuple[ArtifactSpec, ...] = ()
    artifacts_line: int | None = None
    trigger: str | None = None
    trigger_line: int | None = None
    references: tuple[ReferenceOccurrence, ...] = ()
    key_lines: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedFile:
    doc_id: str
    repo: str
    path: str
    blocks: tuple[ParsedBlock, ...]
    includes: tuple[IncludeSpec, ...]
    stages: tuple[tuple[str, int], ...]
    global_variables: tuple[tuple[str, int], ...]
    default_line: int | None = None
    n_lines: int = 0

    @property
    def jobs(self) -> tuple[ParsedBlock, ...]:
        return tuple(b for b in self.blocks if b.kind in {"job", "template"})


@dataclass(frozen=True)
class IncludeEdge:
    src_doc_id: str
    dst_doc_id: str
    kind: str
    line: int
    spec: IncludeSpec


@dataclass(frozen=True)
class UnresolvedInclude:
    doc_id: str
    spec: IncludeSpec
    reason: str


@dataclass(frozen=True)
class ExtendsEdge:
    src_node: str
    dst_node: str
    doc_id: str
    line: int


@dataclass(frozen=True)
class ExtendsResolution:
    merged: dict[str, dict[str, Any]]
    provenance: dict[str, dict[str, SourceRef]]
    edges: tuple[ExtendsEdge, ...]
    unresolved: tuple[tuple[str, str], ...]
    cycles: tuple[tuple[str, ...], ...]


def job_node_id(doc_id: str, name: str) -> str:
    return f"job:{doc_id}:{name}"


def template_node_id(doc_id: str, name: str) -> str:
    return f"template:{doc_id}:{name}"


def block_node_id(doc_id: str, block: ParsedBlock) -> str:
    if block.kind == "template":
        return template_node_id(doc_id, block.name)
    return job_node_id(doc_id, block.name)


def file_node_id(doc_id: str) -> str:
    return f"file:{doc_id}"


def variable_node_id(name: str) -> str:
    return f"variable:{name}"


def stage_node_id(name: str) -> str:
    return f"stage:{name}"


def artifact_node_id(doc_id: str, name: str) -> str:
    return f"artifact:{doc_id}:{name}"


def trigger_node_id(doc_id: str, name: str) -> str:
    return f"trigger:{doc_id}:{name}"


def _trim_end(lines: list[str], start: int, end: int) -> int:
    """Turn PyYAML's exclusive end mark into an inclusive, blank-trimmed line."""
    end = min(max(end, start), len(lines))
    while end > start and not lines[end - 1].strip():
        end -= 1
    return end


def _node_span(key_node: Node, value_node: Node, lines: list[str]) -> tuple[int, int]:
    start = key_node.start_mark.line + 1
    if value_node.end_mark.column == 0:
        end = value_node.end_mark.line
    else:
        end = value_node.end_mark.line + 1
    return start, _trim_end(lines, start, end)


def _mapping_pairs(node: Node | None) -> list[tuple[Node, Node]]:
    if not isinstance(node, MappingNode):
        return []
    return [(k, v) for k, v in node.value]


def _key_line(node: Node | None, key: str) -> int | None:
    for key_node, _value_node in _mapping_pairs(node):
        if isinstance(key_node, ScalarNode) and str(key_node.value) == key:
            return key_node.start_mark.line + 1
    return None


def _collect_key_lines(node: Node | None, prefix: str = "") -> dict[str, int]:
    """Every mapping key's line, as dotted paths (``variables.A``)."""
    lines: dict[str, int] = {}
    if isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            if not isinstance(key_node, ScalarNode):
                continue
            name = str(key_node.value)
            path = f"{prefix}.{name}" if prefix else name
            lines[path] = key_node.start_mark.line + 1
            lines.update(_collect_key_lines(value_node, path))
    elif isinstance(node, SequenceNode):
        for index, value_node in enumerate(node.value):
            path = f"{prefix}.{index}" if prefix else str(index)
            lines.update(_collect_key_lines(value_node, path))
    return lines


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _find_references(node: Node | None, path: tuple[str, ...] = ()) -> list[ReferenceOccurrence]:
    if node is None:
        return []
    found: list[ReferenceOccurrence] = []
    if node.tag == "!reference":
        target: tuple[str, ...] = ()
        if isinstance(node, SequenceNode):
            target = tuple(
                str(value.value) for value in node.value if isinstance(value, ScalarNode)
            )
        elif isinstance(node, ScalarNode):
            target = (str(node.value),)
        found.append(ReferenceOccurrence(path=target, line=node.start_mark.line + 1))
        return found
    if isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            key = str(key_node.value) if isinstance(key_node, ScalarNode) else ""
            found.extend(_find_references(value_node, (*path, key)))
    elif isinstance(node, SequenceNode):
        for index, value_node in enumerate(node.value):
            found.extend(_find_references(value_node, (*path, str(index))))
    return found


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _parse_includes(value_node: Node | None, value: Any, lines: list[str]) -> list[IncludeSpec]:
    if value is None:
        return []
    if isinstance(value, str):
        line = value_node.start_mark.line + 1 if value_node is not None else 1
        return [IncludeSpec("local", value, None, (value,), line, {"local": value})]
    if isinstance(value, dict):
        pairs = _mapping_pairs(value_node)
        node_by_key = {str(k.value): v for k, v in pairs if isinstance(k, ScalarNode)}
        line = value_node.start_mark.line + 1 if value_node is not None else 1
        return [_include_from_dict(value, node_by_key, line)]
    specs: list[IncludeSpec] = []
    if isinstance(value, list) and isinstance(value_node, SequenceNode):
        for item, item_node in zip(value, value_node.value, strict=False):
            line = item_node.start_mark.line + 1
            if isinstance(item, str):
                specs.append(IncludeSpec("local", item, None, (item,), line, {"local": item}))
            elif isinstance(item, dict):
                node_by_key = {
                    str(k.value): v
                    for k, v in _mapping_pairs(item_node)
                    if isinstance(k, ScalarNode)
                }
                specs.append(_include_from_dict(item, node_by_key, line))
    return specs


def _include_from_dict(
    item: dict[str, Any], node_by_key: dict[str, Node], fallback_line: int
) -> IncludeSpec:
    kind = next(
        (
            candidate
            for candidate in ("local", "project", "remote", "template", "component")
            if candidate in item
        ),
        "unknown",
    )
    target = str(item.get(kind, "")) if kind != "unknown" else ""
    line = fallback_line
    if kind in node_by_key:
        line = node_by_key[kind].start_mark.line + 1
    ref = item.get("ref")
    file_value = item.get("file")
    files: tuple[str, ...]
    if file_value is None:
        files = (target,)
    elif isinstance(file_value, list):
        files = tuple(str(part) for part in file_value)
    else:
        files = (str(file_value),)
    return IncludeSpec(kind, target, str(ref) if ref is not None else None, files, line, dict(item))


def _parse_stages(node: Node | None, value: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, list) or not isinstance(node, SequenceNode):
        return ()
    stages = []
    for item, item_node in zip(value, node.value, strict=False):
        stages.append((str(item), item_node.start_mark.line + 1))
    return tuple(stages)


def _parse_variables(node: Node | None, value: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, dict):
        return ()
    variables = []
    for key_node, _value_node in _mapping_pairs(node):
        if isinstance(key_node, ScalarNode):
            variables.append((str(key_node.value), key_node.start_mark.line + 1))
    return tuple(variables)


def _parse_needs(node: Node | None, value: Any) -> tuple[NeedSpec, ...]:
    if not isinstance(value, list) or not isinstance(node, SequenceNode):
        return ()
    needs = []
    for item, item_node in zip(value, node.value, strict=False):
        line = item_node.start_mark.line + 1
        if isinstance(item, str):
            needs.append(NeedSpec(item, None, line, False))
        elif isinstance(item, dict):
            name = item.get("job") or item.get("pipeline") or item.get("project") or "?"
            needs.append(
                NeedSpec(
                    str(name),
                    str(item["project"]) if item.get("project") else None,
                    line,
                    bool(item.get("artifacts", False)),
                )
            )
    return tuple(needs)


def _parse_artifacts(node: Node | None, value: Any, block_name: str) -> tuple[ArtifactSpec, ...]:
    if value is None:
        return ()
    line = node.start_mark.line + 1 if node is not None else 1
    if isinstance(value, dict):
        name = str(value.get("name") or block_name)
        paths = tuple(str(path) for path in _as_list(value.get("paths")))
        return (ArtifactSpec(name, line, paths),)
    return (ArtifactSpec(block_name, line, ()),)


def _parse_block(
    doc_id: str, key_node: Node, value_node: Node, value: Any, lines: list[str]
) -> ParsedBlock:
    name = str(key_node.value)
    start, end = _node_span(key_node, value_node, lines)
    kind = "config"
    if isinstance(value, dict) and name not in RESERVED_TOP_LEVEL:
        kind = "template" if name.startswith(".") else "job"

    key_lines = _collect_key_lines(value_node)

    extends: tuple[str, ...] = ()
    extends_line = None
    if isinstance(value, dict) and "extends" in value:
        extends = tuple(str(part) for part in _as_list(value["extends"]))
        extends_line = key_lines.get("extends")

    stage = None
    stage_line = None
    if isinstance(value, dict) and "stage" in value:
        stage = str(value["stage"])
        stage_line = key_lines.get("stage")

    needs: tuple[NeedSpec, ...] = ()
    needs_line = None
    if isinstance(value, dict) and "needs" in value:
        needs = _parse_needs(_mapping_value_node(value_node, "needs"), value["needs"])
        needs_line = key_lines.get("needs")

    dependencies: tuple[str, ...] = ()
    dependencies_line = None
    if isinstance(value, dict) and "dependencies" in value:
        dependencies = tuple(str(part) for part in _as_list(value["dependencies"]))
        dependencies_line = key_lines.get("dependencies")

    variables = ()
    if isinstance(value, dict) and "variables" in value:
        variables = _parse_variables(
            _mapping_value_node(value_node, "variables"), value["variables"]
        )

    artifacts: tuple[ArtifactSpec, ...] = ()
    artifacts_line = None
    if isinstance(value, dict) and "artifacts" in value:
        artifacts_node = _mapping_value_node(value_node, "artifacts")
        artifacts = _parse_artifacts(artifacts_node, value["artifacts"], name)
        artifacts_line = key_lines.get("artifacts")

    trigger = None
    trigger_line = None
    if isinstance(value, dict) and "trigger" in value:
        trigger_value = value["trigger"]
        if isinstance(trigger_value, dict):
            trigger = str(trigger_value.get("project") or trigger_value.get("include") or "trigger")
        else:
            trigger = str(trigger_value)
        trigger_line = key_lines.get("trigger")

    return ParsedBlock(
        name=name,
        kind=kind,
        start_line=start,
        end_line=end,
        key_line=key_node.start_mark.line + 1,
        data=value,
        extends=extends,
        extends_line=extends_line,
        stage=stage,
        stage_line=stage_line,
        needs=needs,
        needs_line=needs_line,
        dependencies=dependencies,
        dependencies_line=dependencies_line,
        variables=variables,
        artifacts=artifacts,
        artifacts_line=artifacts_line,
        trigger=trigger,
        trigger_line=trigger_line,
        references=tuple(_find_references(value_node)),
        key_lines=key_lines,
    )


def _mapping_value_node(node: Node | None, key: str) -> Node | None:
    for key_node, value_node in _mapping_pairs(node):
        if isinstance(key_node, ScalarNode) and str(key_node.value) == key:
            return value_node
    return None


def parse_file(doc: Document) -> ParsedFile:
    lines = doc.text.splitlines()
    try:
        nodes = list(yaml.compose_all(doc.text, Loader=CILoader))
        values = list(yaml.load_all(doc.text, Loader=CILoader))
    except yaml.YAMLError as exc:
        raise ValueError(f"{doc.doc_id}: invalid YAML: {exc}") from exc
    if len(nodes) != len(values):
        raise ValueError(f"{doc.doc_id}: compose/load document count mismatch")

    blocks: list[ParsedBlock] = []
    includes: list[IncludeSpec] = []
    stages: list[tuple[str, int]] = []
    global_variables: list[tuple[str, int]] = []
    default_line: int | None = None

    for node, value in zip(nodes, values, strict=True):
        if value is None:
            continue
        if not isinstance(node, MappingNode) or not isinstance(value, dict):
            raise ValueError(f"{doc.doc_id}: top-level YAML document must be a mapping")
        for key_node, value_node in node.value:
            key = str(key_node.value)
            child_value = value.get(key)
            if key == "include":
                includes.extend(_parse_includes(value_node, child_value, lines))
                blocks.append(_parse_block(doc.doc_id, key_node, value_node, child_value, lines))
            elif key == "stages":
                stages.extend(_parse_stages(value_node, child_value))
                blocks.append(_parse_block(doc.doc_id, key_node, value_node, child_value, lines))
            elif key == "variables":
                global_variables.extend(_parse_variables(value_node, child_value))
                blocks.append(_parse_block(doc.doc_id, key_node, value_node, child_value, lines))
            elif key == "default":
                default_line = key_node.start_mark.line + 1
                blocks.append(_parse_block(doc.doc_id, key_node, value_node, child_value, lines))
            else:
                blocks.append(_parse_block(doc.doc_id, key_node, value_node, child_value, lines))

    return ParsedFile(
        doc_id=doc.doc_id,
        repo=doc.repo,
        path=doc.path,
        blocks=tuple(blocks),
        includes=tuple(includes),
        stages=tuple(stages),
        global_variables=tuple(global_variables),
        default_line=default_line,
        n_lines=len(lines),
    )


def parse_repo(docs: Iterable[Document]) -> dict[str, ParsedFile]:
    return {doc.doc_id: parse_file(doc) for doc in docs}


class IncludeProvider(Protocol):
    def resolve_local(self, from_doc: Document, path: str) -> Document | None: ...

    def resolve_project(self, project: str, ref: str | None, path: str) -> Document | None: ...

    def resolve_remote(self, url: str) -> Document | None: ...


def _spec_targets(spec: IncludeSpec) -> list[str]:
    if spec.kind in {"local", "project"}:
        return [path for path in spec.files if path]
    if spec.kind == "remote":
        return [spec.target]
    return []


def resolve_includes(
    docs: dict[str, Document],
    parsed: dict[str, ParsedFile],
    provider: IncludeProvider,
    *,
    max_depth: int = 8,
) -> tuple[tuple[IncludeEdge, ...], tuple[UnresolvedInclude, ...]]:
    edges: list[IncludeEdge] = []
    unresolved: list[UnresolvedInclude] = []

    for doc_id in sorted(parsed):
        doc = docs[doc_id]
        for spec in parsed[doc_id].includes:
            if spec.kind == "local":
                targets = _spec_targets(spec)
                for path in targets:
                    target = provider.resolve_local(doc, path)
                    if target is None:
                        unresolved.append(
                            UnresolvedInclude(doc_id, spec, f"local include not found: {path}")
                        )
                    else:
                        edges.append(IncludeEdge(doc_id, target.doc_id, "include", spec.line, spec))
            elif spec.kind == "project":
                for path in _spec_targets(spec):
                    target = provider.resolve_project(spec.target, spec.ref, path)
                    if target is None:
                        unresolved.append(
                            UnresolvedInclude(
                                doc_id,
                                spec,
                                f"project include unresolved: {spec.target}@{spec.ref} {path}",
                            )
                        )
                    else:
                        edges.append(IncludeEdge(doc_id, target.doc_id, "include", spec.line, spec))
            elif spec.kind == "remote":
                target = provider.resolve_remote(spec.target)
                if target is None:
                    unresolved.append(
                        UnresolvedInclude(doc_id, spec, f"remote include not pinned: {spec.target}")
                    )
                else:
                    edges.append(IncludeEdge(doc_id, target.doc_id, "include", spec.line, spec))
            else:
                unresolved.append(
                    UnresolvedInclude(doc_id, spec, f"{spec.kind} include is a stub in the pilot")
                )

    # Depth/cycle check over the resolved edge set.  This is a statement about
    # the fixture, not a silent best-effort traversal.
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.src_doc_id, []).append(edge.dst_doc_id)

    def walk(node: str, stack: tuple[str, ...]) -> None:
        if node in stack:
            raise ValueError(f"include cycle: {' -> '.join((*stack, node))}")
        if len(stack) >= max_depth:
            raise ValueError(f"include depth > {max_depth} at {node}")
        for child in adjacency.get(node, []):
            walk(child, (*stack, node))

    for start in adjacency:
        walk(start, ())
    return tuple(edges), tuple(unresolved)


def resolve_extends(
    parsed: dict[str, ParsedFile],
) -> ExtendsResolution:
    jobs: dict[str, list[tuple[str, ParsedBlock]]] = {}
    defaults: dict[str, Any] = {}
    default_provenance: dict[str, SourceRef] = {}
    for doc_id in sorted(parsed):
        for block in parsed[doc_id].blocks:
            if block.name == "default" and isinstance(block.data, dict):
                for key, value in block.data.items():
                    defaults[key] = value
                    default_provenance[key] = SourceRef(
                        doc_id, block.key_lines.get(key, block.key_line)
                    )
            if block.kind in {"job", "template"}:
                jobs.setdefault(block.name, []).append((doc_id, block))

    merged: dict[str, dict[str, Any]] = {}
    provenance: dict[str, dict[str, SourceRef]] = {}
    edges: list[ExtendsEdge] = []
    unresolved: list[tuple[str, str]] = []
    cycles: list[tuple[str, ...]] = []
    completed: set[str] = set()

    def resolve(name: str, stack: tuple[str, ...]) -> dict[str, Any]:
        if name in stack:
            cycle = (*stack, name)
            cycles.append(cycle)
            raise ValueError(f"extends cycle: {' -> '.join(cycle)}")
        if name in completed:
            return merged[name]
        candidates = jobs.get(name)
        if not candidates:
            raise KeyError(name)
        doc_id, block = candidates[-1]
        # GitLab's ``default:`` keys are implicit for every job; extends bases
        # and the job itself override them in that order.
        config: dict[str, Any] = dict(defaults)
        prov: dict[str, SourceRef] = dict(default_provenance)
        for base in block.extends:
            if base not in jobs:
                unresolved.append((name, base))
                continue
            base_doc_id, base_block = jobs[base][-1]
            edges.append(
                ExtendsEdge(
                    src_node=block_node_id(doc_id, block),
                    dst_node=block_node_id(base_doc_id, base_block),
                    doc_id=doc_id,
                    line=block.extends_line or block.start_line,
                )
            )
            base_config = resolve(base, (*stack, name))
            config = _deep_merge(config, base_config)
            prov.update(provenance[base])
        if isinstance(block.data, dict):
            config = _deep_merge(config, block.data)
            for key, line in block.key_lines.items():
                prov[key] = SourceRef(doc_id, line)
        merged[name] = config
        provenance[name] = prov
        completed.add(name)
        return config

    for name in sorted(jobs):
        try:
            resolve(name, ())
        except KeyError:
            # A base that is not a job in the fixture is reported in unresolved;
            # this branch is only reachable if the job list changes mid-loop.
            continue
    return ExtendsResolution(
        merged=merged,
        provenance=provenance,
        edges=tuple(edges),
        unresolved=tuple(unresolved),
        cycles=tuple(cycles),
    )


def parse_documents(docs: Iterable[Document]) -> dict[str, ParsedFile]:
    return parse_repo(docs)


def path_for_repo(repo: str, commit: str, path: str) -> tuple[str, str, str]:
    return (repo, commit, path.lstrip("/"))


def load_yaml_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")
