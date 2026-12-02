from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from corpus.build import build_all

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def pilot_config(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    base = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text(encoding="utf-8"))
    config = copy.deepcopy(base)
    temp = tmp_path_factory.mktemp("ir-bench")
    config["paths"]["processed"] = str(temp / "processed")
    config["paths"]["results"] = str(temp / "results")
    path = temp / "pilot.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config


@pytest.fixture(scope="session")
def built(pilot_config: tuple[Path, dict]) -> dict:
    path, config = pilot_config
    build_all(path)
    return config


@pytest.fixture(scope="session")
def processed_root(built: dict) -> Path:
    return Path(built["paths"]["processed"])
