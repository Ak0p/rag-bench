SHELL := /bin/bash
CONFIG ?= configs/pilot.yaml

.PHONY: setup build pilot check lint test clean

setup:
	uv sync --python 3.11

build:
	uv run python -m corpus.build --config $(CONFIG)

pilot: build
	uv run python -m eval.run --config $(CONFIG)

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest

lint:
	uv run ruff check .

test:
	uv run pytest

clean:
	rm -rf data/processed results/*.parquet results/*.json .pytest_cache .ruff_cache
