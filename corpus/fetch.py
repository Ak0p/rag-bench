"""One-time, pinned fixture fetch.

The pilot never touches the network.  This command downloads the two public
GitLab projects named in the checked-in manifest, at the exact commit SHAs in
that manifest, and writes the YAML blobs under ``data/raw/fixture_ci``.  The
test suite checks that those files are present; it does not call this module's
network path.

Usage:
    uv run python -m corpus.fetch --manifest data/raw/fixture_ci/manifest.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "ir-bench-fixture-fetch/0.1"


class FetchError(RuntimeError):
    """Network or fixture layout error.  Never swallowed silently."""


@dataclass(frozen=True)
class FixtureRepo:
    name: str
    slug: str
    project_id: int
    commit: str
    ref: str
    entry: str
    dest: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FixtureRepo:
        return cls(
            name=data["name"],
            slug=data["slug"],
            project_id=int(data["project_id"]),
            commit=data["commit"],
            ref=data["ref"],
            entry=data.get("entry", ".gitlab-ci.yml"),
            dest=data["dest"],
        )


@dataclass(frozen=True)
class FixtureManifest:
    corpus: str
    repos: tuple[FixtureRepo, ...]
    project_map: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> FixtureManifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            corpus=data["corpus"],
            repos=tuple(FixtureRepo.from_dict(r) for r in data["repos"]),
            project_map=dict(data.get("project_map") or {}),
        )


def _http_get(url: str, *, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise FetchError(f"GET {url} failed: {exc}") from exc


def _gitlab_tree(project_id: int, commit: str, *, per_page: int = 100) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    page = 1
    while True:
        url = (
            f"https://gitlab.com/api/v4/projects/{project_id}/repository/tree"
            f"?recursive=true&per_page={per_page}&ref={urllib.parse.quote(commit)}&page={page}"
        )
        batch = json.loads(_http_get(url))
        if not batch:
            break
        files.extend(item for item in batch if item.get("type") == "blob")
        page += 1
    return files


def _gitlab_raw(project_id: int, commit: str, path: str) -> bytes:
    quoted = urllib.parse.quote(path, safe="")
    url = (
        f"https://gitlab.com/api/v4/projects/{project_id}/repository/files/"
        f"{quoted}/raw?ref={urllib.parse.quote(commit)}"
    )
    return _http_get(url)


def _wanted(path: str) -> bool:
    """The CI fixture is the pipeline library, not the repository READMEs."""
    return path.endswith((".yml", ".yaml"))


def fetch_repo(repo: FixtureRepo, root: Path, *, force: bool = False) -> int:
    destination = root / repo.dest
    destination.mkdir(parents=True, exist_ok=True)
    files = [item["path"] for item in _gitlab_tree(repo.project_id, repo.commit)]
    wanted = sorted(path for path in files if _wanted(path))
    if repo.entry not in wanted:
        raise FetchError(f"{repo.name}: entry file {repo.entry} missing at {repo.commit}")

    downloaded = 0
    for path in wanted:
        target = destination / path
        if target.exists() and not force:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_gitlab_raw(repo.project_id, repo.commit, path))
        downloaded += 1
        # Be a polite API client; this runs once, not in the benchmark path.
        time.sleep(0.02)
    return downloaded


def fetch_all(manifest_path: Path, *, root: Path, force: bool = False) -> dict[str, int]:
    manifest = FixtureManifest.load(manifest_path)
    counts: dict[str, int] = {}
    for repo in manifest.repos:
        counts[repo.name] = fetch_repo(repo, root, force=force)
    fetched_path = root / "FETCHED.json"
    fetched_path.write_text(
        json.dumps(
            {
                "corpus": manifest.corpus,
                "fetched_at_unix": int(time.time()),
                "repos": [
                    {"name": r.name, "commit": r.commit, "ref": r.ref, "dest": r.dest}
                    for r in manifest.repos
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return counts


def repo_root(manifest_path: Path) -> Path:
    """``manifest_path`` lives at data/raw/fixture_ci/manifest.json.

    Repository ``dest`` values are relative to the fixture directory, so the
    two projects land side by side without a ``data/data`` path.
    """
    return manifest_path.parent


def ensure_fixture(manifest_path: Path) -> FixtureManifest:
    """Fail loudly (and offline) when the checked-in fixture is incomplete."""
    if not manifest_path.exists():
        raise FetchError(
            f"missing fixture manifest {manifest_path}; "
            "run `uv run python -m corpus.fetch --manifest "
            f"{manifest_path}` once with network access"
        )
    manifest = FixtureManifest.load(manifest_path)
    root = repo_root(manifest_path)
    for repo in manifest.repos:
        directory = root / repo.dest
        if not directory.exists():
            raise FetchError(
                f"missing fixture directory {directory}; run the pinned fetch command "
                "from README.md"
            )
        if not any(directory.rglob("*.yml")):
            raise FetchError(f"fixture directory {directory} has no YAML files")
        if not (directory / repo.entry).exists():
            raise FetchError(f"{directory / repo.entry}: entry file missing")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/fixture_ci/manifest.json"),
    )
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    manifest_path = args.manifest
    root = repo_root(manifest_path)
    counts = fetch_all(manifest_path, root=root, force=args.force)
    print(json.dumps({"root": str(root), "downloaded": counts}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
