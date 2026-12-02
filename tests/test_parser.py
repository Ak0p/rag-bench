from __future__ import annotations

from pathlib import Path

import pytest

from contracts.schemas import Document
from corpus.build import FixtureIncludeProvider, load_ci_docs
from corpus.parse_yaml import parse_file, parse_repo, resolve_extends, resolve_includes


def _doc(path: str, text: str, doc_id: str | None = None) -> Document:
    return Document(
        doc_id=doc_id or f"repo@sha:{path}",
        repo="repo",
        commit="sha",
        path=path,
        text=text,
    )


def test_multi_document_anchors_merge_and_reference() -> None:
    text = """default: &defaults
  image: alpine
  before_script:
    - echo default
.base:
  script:
    - echo base
job:
  <<: *defaults
  extends: .base
  needs: [other]
  script:
    - !reference [.base, script]
"""
    parsed = parse_file(_doc("pipeline.yml", text))
    assert [block.name for block in parsed.blocks] == ["default", ".base", "job"]
    job = next(block for block in parsed.blocks if block.name == "job")
    assert job.data["image"] == "alpine"
    assert job.extends == (".base",)
    assert job.references[0].target == ".base"
    assert job.references[0].path == (".base", "script")
    assert job.needs[0].name == "other"


def test_multi_document_file_still_parses() -> None:
    parsed = parse_file(
        _doc(
            "multi.yml",
            "---\nfirst:\n  script: echo one\n---\nsecond:\n  script: echo two\n",
        )
    )
    assert [block.name for block in parsed.blocks] == ["first", "second"]


def test_extends_resolution_merges_and_keeps_provenance() -> None:
    base = _doc(
        "base.yml",
        """base_job:
  stage: build
  variables:
    A: '1'
""",
    )
    child = _doc(
        "child.yml",
        """child_job:
  extends: base_job
  stage: test
""",
    )
    default = _doc(
        "default.yml",
        """default:
  image: alpine
  before_script:
    - echo default
""",
    )
    parsed = parse_repo([default, base, child])
    resolved = resolve_extends(parsed)
    assert resolved.merged["child_job"]["stage"] == "test"
    assert resolved.merged["child_job"]["variables"] == {"A": "1"}
    assert resolved.merged["child_job"]["image"] == "alpine"
    assert resolved.provenance["child_job"]["variables"].doc_id == base.doc_id
    assert resolved.provenance["child_job"]["variables.A"].doc_id == base.doc_id
    assert resolved.provenance["child_job"]["stage"].doc_id == child.doc_id
    assert resolved.provenance["child_job"]["image"].doc_id == default.doc_id
    assert len(resolved.edges) == 1


def test_extends_cycle_is_loud() -> None:
    a = _doc("a.yml", "a:\n  extends: b\n")
    b = _doc("b.yml", "b:\n  extends: a\n")
    with pytest.raises(ValueError, match="extends cycle"):
        resolve_extends(parse_repo([a, b]))


class _DictProvider:
    def __init__(self, docs: list[Document]) -> None:
        self.by_path = {doc.path: doc for doc in docs}

    def resolve_local(self, from_doc: Document, path: str) -> Document | None:
        return self.by_path.get(path.lstrip("/"))

    def resolve_project(self, project: str, ref: str | None, path: str) -> Document | None:
        return None

    def resolve_remote(self, url: str) -> Document | None:
        return None


def test_include_cycle_is_loud() -> None:
    a = _doc("a.yml", "include:\n  - local: '/b.yml'\n")
    b = _doc("b.yml", "include:\n  - local: '/a.yml'\n")
    docs = [a, b]
    parsed = parse_repo(docs)
    with pytest.raises(ValueError, match="include cycle"):
        resolve_includes(
            {doc.doc_id: doc for doc in docs},
            parsed,
            _DictProvider(docs),
        )


def test_fixture_has_cross_repo_project_include(repo_root: Path) -> None:
    docs, manifest = load_ci_docs(repo_root / "data" / "raw" / "fixture_ci")
    parsed = parse_repo(docs.values())
    edges, unresolved = resolve_includes(docs, parsed, FixtureIncludeProvider(docs, manifest))
    timeline = "gitlab-ci-utils/gitlab-pipeline-timeline@ca47418ed409:.gitlab-ci.yml"
    timeline_edges = [edge for edge in edges if edge.src_doc_id == timeline]
    assert len(timeline_edges) == 4
    assert all("gitlab-ci-templates@6237d8dc9a4a" in edge.dst_doc_id for edge in timeline_edges)
    assert all(item.spec.kind in {"template", "component", "remote"} for item in unresolved)


def test_fixture_reference_points_at_template() -> None:
    docs, _manifest = load_ci_docs(Path("data/raw/fixture_ci"))
    parsed = parse_repo(docs.values())
    doc_id = "gitlab-ci-utils/gitlab-ci-templates@6237d8dc9a4a:jobs/Container-Build.gitlab-ci.yml"
    job = next(block for block in parsed[doc_id].blocks if block.name == "container_build")
    assert job.references[0].target == ".container_registry_credentials"
    assert job.references[0].line == 37
