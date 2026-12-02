from __future__ import annotations

import copy
from pathlib import Path

import pyarrow.parquet as pq

from contracts.schemas import RESULT_COLUMNS
from contracts.validate import validate_rows
from eval.harness import _arm_configs, run_corpus, write_results


def test_run_rows_write_and_validate(pilot_config, processed_root: Path, tmp_path: Path) -> None:
    _config_path, base = pilot_config
    config = copy.deepcopy(base)
    config["corpora"]["fixture_ci"]["chunkers"] = ["per_job"]
    config["per_corpus_arms"] = {"fixture_ci": ["a"]}
    rows = run_corpus(
        "fixture_ci",
        config,
        processed_root=processed_root,
        arms=_arm_configs(config),
        seeds=[0],
    )
    assert len(rows) == 10
    assert all(row["tool_calls"] <= 1 for row in rows)
    validate_rows(rows)
    output = tmp_path / "schema.parquet"
    table = write_results(rows, output)
    assert table.column_names == list(RESULT_COLUMNS)
    read_back = pq.read_table(output).to_pylist()
    assert len(read_back) == 10
    validate_rows(read_back)
    assert read_back[0]["server_tokens"] == 0
