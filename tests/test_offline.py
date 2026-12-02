from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest

from corpus.build import build_corpus
from eval.harness import _arm_configs, run_corpus


@pytest.mark.offline
def test_build_and_run_with_sockets_disabled(pilot_config, repo_root: Path, tmp_path: Path) -> None:
    _config_path, base = pilot_config
    config = copy.deepcopy(base)
    config["paths"]["processed"] = str(tmp_path / "processed")
    config["paths"]["results"] = str(tmp_path / "results")
    config["corpora"] = {"fixture_text": config["corpora"]["fixture_text"]}
    config["corpora"]["fixture_text"]["raw"] = str(repo_root / "data" / "raw" / "fixture_text")
    config["per_corpus_arms"] = {"fixture_text": ["a", "bm25"]}
    config["seeds"] = [0]

    with (
        patch("socket.socket.connect", side_effect=OSError("network disabled")),
        patch("socket.create_connection", side_effect=OSError("network disabled")),
    ):
        build_corpus("fixture_text", config)
        rows = run_corpus(
            "fixture_text",
            config,
            processed_root=Path(config["paths"]["processed"]),
            arms=_arm_configs(config),
            seeds=[0],
        )
    assert len(rows) == 20
    assert all(row["stop_reason"] in {"final", "budget_exhausted"} for row in rows)
