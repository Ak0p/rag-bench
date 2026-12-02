# IR benchmark skeleton — retrieval as an MCP tool surface

This is the stage-1 skeleton for the Information Retrieval project **“Graph
retrieval or multi-hop dense retrieval? When structure pays for itself.”**

The unit under test is **the MCP tool surface plus the tool-call budget**, not an
in-process retrieval pipeline:

| Arm | Tool surface | Budget |
|---|---|---|
| A — flat, single | `search`, `fetch` | 1 |
| B — flat, agentic | `search`, `fetch` | ≤ 5 |
| C — graph, single | `graph_search`, `expand`, `fetch` | 1 |
| D — graph, agentic | `graph_search`, `expand`, `fetch` | ≤ 5 |
| S — structured baseline | `resolve`, `fetch` | ≤ 5 (deterministic) |
| BM25 | `search` on a lexical backend | 1 |

A/B/C/D are one `AgentLoop(tools, max_tool_calls)` implementation. There are no
four arm classes. The pilot runs offline against an in-process mock MCP server
and a deterministic `ScriptedLLM`; the production path is a real MCP stdio
client plus an OpenAI-compatible LLM. No agent framework is used.

## Quick start

Requirements: macOS/Linux, [`uv`](https://docs.astral.sh/uv/), network access
only for the one-time fixture fetch. The pilot itself is offline.

```bash
# once, if uv is missing
curl -LsSf https://astral.sh/uv/install.sh | sh

uv sync --python 3.11

make check        # ruff + ruff format --check + pytest (offline)
make pilot        # build processed fixtures, run 6 arms × 2 seeds, write parquet
```

`make pilot` writes:

- `results/pilot.parquet` — 340 rows, one per `(corpus, arm, chunker, qid, seed)`
- `results/pilot.manifest.json` — configuration, row counts and measured index cost
- `data/processed/fixture_ci/` and `data/processed/fixture_text/` — documents,
  chunks, graphs, queries and provenance

It prints the first 10 result rows. The first rows come from BM25 on the CI
fixture; the numbers prove the plumbing, not the research hypothesis.

## What the pilot actually contains

- **CI fixture:** two pinned public GitLab projects —
  `gitlab-ci-utils/gitlab-ci-templates` at tag `54.0.1`
  (`6237d8dc9a4a`) and its consumer
  `gitlab-ci-utils/gitlab-pipeline-timeline` at `ca47418ed409`.
  93 committed YAML files, 168 jobs/templates, 131 resolved `include:` edges,
  62 `extends:` edges. The consumer includes the template project remotely at a
  pinned ref, so the graph crosses repository boundaries.
- **Text fixture:** 10 short narrative documents in `data/raw/fixture_text/`.
- **Queries:** 20 span-annotated queries, 10 CI + 10 text, in the raw fixture
  directories. Gold evidence is source line spans, never chunk IDs.
- **Chunkers:** `per_job` (main CI grid) and `line_window` (sensitivity strip).
- **Graph variants:** `exact` (syntactic only) and `augmented` (`exact` plus
  cosine `semantic_similar` edges). Both are written per corpus; C/D select one
  by config. The pilot selects `exact` on CI and `augmented` on text.
- **Arms:** `bm25`, `a`, `b`, `c`, `d`, `s`; CI runs all six. The text fixture
  runs the five non-structured arms because S is a CI-specific deterministic
  resolver.
- **Seeds:** 2. `ScriptedLLM` is deterministic; the seed only rotates which
  returned citations the mock places in the final context, so it exercises
  `recall_of_cited` and MRR/NDCG without changing retrieval.

## The MCP boundary

The local server implements exactly the five tools in `CONTRACTS.md`.
The harness talks to it through `LocalToolSurface` in-process for the pilot, and
through `StdioMCPClient` (real MCP JSON-RPC over stdio) in
`tests/test_mcp_stdio.py`. The production server must satisfy the same names,
inputs and outputs; `AzureSearchToolSurface` is a loud stub.

Run the local server manually:

```bash
uv run python -m server.mcp_server \
  --config configs/pilot.yaml \
  --corpus fixture_ci \
  --chunker per_job \
  --retriever vector \
  --graph-variant exact \
  --stdio
```

## What is real, what is mocked, what is stubbed

| Piece | Status |
|---|---|
| GitLab CI parser (`include`, `extends`, `!reference`, anchors/merge, multi-doc, provenance) | implemented |
| Span → chunk mapping, overlap ≥ 1 line | implemented |
| BM25, numpy cosine backend, `VectorBackend` interface | implemented |
| Graph builder, exact + augmented variants, graph stats | implemented |
| Agent loop, budget accounting, citation union vs cited set | implemented |
| Metrics, Parquet rows, contract validation | implemented |
| Local MCP server + stdio client | implemented |
| `FixtureEmbedder` | mock for offline tests/pilot |
| `ScriptedLLM` | mock for offline tests/pilot |
| HTTP `Embedder` (TEI/Ollama/OpenAI) | implemented, not used by pilot |
| OpenAI-compatible `LLMClient` | implemented, not used by pilot |
| `QdrantBackend` | stub — raises at construction |
| MultiHop-RAG loader | stub — raises |
| GraphRAG-Bench loader | stub — raises |
| Azure AI Search tool surface | stub — raises |
| LLM-inferred concept edges | stub — raises if enabled |

## Embedding providers

The harness never loads a model in-process; all embeddings go over HTTP.

- `kind: fixture` — deterministic offline feature hashing, used by the pilot.
- `kind: http`, `provider: tei` — a Hugging Face TEI server.
- `kind: http`, `provider: ollama` — an Ollama server.
- `kind: openai` (or `kind: http`, `provider: openai`) — the OpenAI
  embeddings endpoint.

OpenAI example:

```yaml
embedding:
  kind: openai
  model: text-embedding-3-small
  url: https://api.openai.com/v1
  dimensions: 1024        # optional; must match the index
  # api_key: set OPENAI_API_KEY in the environment instead of committing it
  batch_size: 32
```

The OpenAI client sends `model`, `input`, optional `dimensions` and
`encoding_format`, and takes `index_cost_tokens` from the response's
`usage.prompt_tokens`. A response without that usage field raises rather than
falling back to an estimate. TEI/Ollama responses do not report usage, so their
token count is the documented local estimate.

## Layout

```
contracts/     schemas.py, span_to_chunk.py, validate.py
corpus/        fetch.py, parse_yaml.py, chunks.py, graph_build.py, build.py
corpus/loaders multihop_rag.py, graphrag_bench.py (stubs)
index/         bm25.py, flat.py, embedder.py, backends/{numpy,qdrant}.py
server/        mcp_server.py, tools.py, mocks.py
arms/          loop.py, llm.py, prompts.py
eval/          metrics.py, harness.py, run.py
configs/       pilot.yaml, full.yaml
data/raw/      pinned fixture (committed)
data/processed generated by `make build`
results/       generated by `make pilot`
tests/         offline suite
```

## One-time fixture fetch

The raw fixture is committed, so this is only needed if it is missing or you
want to re-download it. It downloads the exact SHAs in
`data/raw/fixture_ci/manifest.json`:

```bash
uv run python -m corpus.fetch --manifest data/raw/fixture_ci/manifest.json
```

`corpus.fetch` is the only module in the repository that touches the network.
`make check` never calls it.

## Full grid

`configs/full.yaml` documents the target 3-corpus × arms × 3-seed grid. Its
external corpus loaders and the Azure-backed surface are stubs, and they fail
loudly. The checked-in pilot is deliberately not presented as evidence for H1–H3:
the embedder and LLM are fixtures. See `PLAN.md` for what is implemented, what
is stubbed, and the measured fixture indexing cost.
