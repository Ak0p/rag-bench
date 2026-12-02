# PLAN — what is implemented, what is stubbed, and what the pilot measured

## Status

The skeleton runs end to end:

```bash
uv sync --python 3.11
make check        # 54 tests, offline
make pilot        # 340 rows -> results/pilot.parquet
```

The pilot proves the plumbing, the metric code and the budget accounting. It is
**not** evidence for H1–H3: the pilot uses a deterministic feature-hashing
`FixtureEmbedder` and a `ScriptedLLM`, not BGE-M3 and a real generator.

## Implemented

- Pinned fixture collection (`corpus/fetch.py`) for two public GitLab projects
  with a real cross-repository `include:` chain. The raw YAML is committed, so
  tests and the pilot are offline.
- PyYAML front end (`corpus/parse_yaml.py`): multi-document files, anchors/merge
  keys, `!reference`, local/project includes, recursive `extends`, cycle and
  depth checks, and per-key provenance (`processed/<corpus>/provenance.jsonl`).
- Two chunkers behind `Chunker`: `per_job` and `line_window`.
- Exact graph builder plus `augmented` semantic edges; node/edge source spans;
  edge-kind counts, mean degree and clustering coefficient per variant.
- `BM25Index`, `FlatIndex`, `NumpyVectorBackend`, and a loud `QdrantBackend`
  stub.
- MCP server with `search`, `graph_search`, `expand`, `resolve`, `fetch`; a
  real MCP stdio client (`StdioMCPClient`) and an in-process mock surface.
- One `AgentLoop(tools, max_tool_calls)` for A/B/C/D, plus the deterministic
  `StructuredRunner` for S.
- Gold-span → chunk mapping, `recall@k`, `recall@budget`,
  `recall_of_cited`, MRR, nDCG, token F1, exact match.
- Parquet result rows validated against the frozen columns, plus a run manifest.
- 20 authored span-annotated queries (10 CI, 10 text) and 54 offline tests.

## Stubbed, and loud about it

| Stub | Behaviour |
|---|---|
| `QdrantBackend` | raises `NotImplementedError` at construction |
| MultiHop-RAG loader | raises at load |
| GraphRAG-Bench loader | raises at load |
| `AzureSearchToolSurface` | raises at construction |
| LLM-inferred concept edges | raises if `llm_concept_edges: true` |
| HTTP/OpenAI embedder, OpenAI-compatible LLM | implemented but not exercised by the pilot |

`configs/full.yaml` is the intended 3-corpus grid; running it without the
missing corpora fails instead of silently producing a pilot-sized grid.

## Measured fixture indexing cost

Measured on this machine by `corpus/build.py`; stored in
`data/processed/<corpus>/dataset.json` and repeated in
`results/pilot.manifest.json`. Token counts are the fixture embedder's local
tokenizer, not an API bill.

| Corpus | Index | Wall seconds | Tokens | Nodes | Edges | Mean degree | Clustering |
|---|---|---:|---:|---:|---:|---:|---:|
| CI | graph `exact` | 0.002115 | 0 | 539 | 831 | 3.083488 | 0.092104 |
| CI | graph `augmented` | 0.008022 | 14,282 | 539 | 1071 | 3.580705 | 0.170438 |
| CI | flat `per_job` (241 chunks) | 0.004764 | 17,295 | — | — | — | — |
| CI | flat `line_window` (140 chunks) | 0.006696 | 24,261 | — | — | — | — |
| CI | BM25 `per_job` | 0.002028 | 0 | — | — | — | — |
| CI | BM25 `line_window` | 0.002563 | 0 | — | — | — | — |
| Text | graph `augmented` | 0.000827 | 1,904 | 10 | 30 | 4.200000 | 0.420000 |
| Text | graph `exact` | 0.000025 | 0 | 10 | 0 | 0.000000 | 0.000000 |
| Text | flat/BM25 `line_window` | 0.000739 / 0.000270 | 1,904 / 0 | — | — | — | — |

The fixture graph's exact variant has 831 edges: 131 `include`, 62 `extends`,
38 `needs`, 114 `stage`, 309 `variable`, 168 `artifact`, 8 `trigger`, 1
`reference`. The artifact count is high because the included `default:` block
declares `artifacts`, which GitLab applies to every job; the model preserves
that inherited relation. The augmented variant adds 240 `semantic_similar`
edges at threshold 0.55 and top-k 3. Four GitLab-provided `template:` includes are
recorded as unresolved because they are not vendored.

## Pilot grid and output

- CI: 240 rows = 10 queries × 2 seeds × 2 chunkers × 6 arms.
- Text: 100 rows = 10 queries × 2 seeds × 1 chunker × 5 arms (S is CI-only).
- `results/pilot.parquet` has the 23 frozen columns; `make pilot` prints the
  first 10 rows.

The first 10 rows are BM25 on the CI fixture; their values are illustrative
only. The useful observation for the skeleton is the gap between
`recall@budget` and `recall_of_cited` on graph arms: the tools return a large
citation union, while the mock agent places only a small subset in the final
answer. That is exactly the accounting the experiment needs.

## Decisions and open questions

Choices made to keep the contracts coherent are documented in
`CONTRACTS.md` §6. The ones worth calling out:

1. **`per_job` includes file-level config blocks.** A graph edge for `include:`
   or a global variable must be citable as a chunk; otherwise invariant 2 is
   violated.
2. **CI documents are committed YAML files.** READMEs and images are outside
   the CI index. A full collector can widen the boundary, but the schema stays.
3. **`dependencies:` becomes a `needs` edge** with `meta.relation`, because the
   edge-kind set is frozen.
4. **S runs on CI only.** `resolve` is defined over `job/include/template/
   variable`, not text documents.
5. **The design note mentions a Hybrid RRF baseline, but the task arm table does
   not include it.** RRF is not implemented; adding it would add a seventh arm,
   not a fourth index type.
6. **The mock seed is not a retrieval seed.** `ScriptedLLM` is deterministic;
   the seed only rotates which returned citations it cites in the final answer.
   A real 3-seed run will use the real LLM/embedder configuration.
7. **Index cost tokens for real runs need provider usage.** The pilot's local
   tokenizer is labeled as such; the full run must take usage from the embedding
   server rather than reuse this estimate.
8. **Duplicate job names across included files use lexical document order.**
   The fixture's cross-repository `lint_css` override resolves correctly because
   the consumer sorts after the template project, but a full collector should
   use GitLab include order as the precedence key. This is a known limitation of
   the skeleton, not a hidden default.
9. **GitLab-provided `template:`/`component:` includes are recorded, not
   fetched.** The four in the fixture are written to
   `include_unresolved.jsonl` and reported. `remote:` includes are a hard build
   error, because the specification requires them to be pinned.

## Next steps

1. Collect 30–50 real CI repositories, not a 2-repository fixture, and author
   the 60 CI queries with source spans.
2. Implement the MultiHop-RAG and GraphRAG-Bench “novel” loaders with span
   annotations; keep the same `docs/chunks/queries` contracts.
3. Connect the HTTP/OpenAI `Embedder` and the OpenAI-compatible `LLMClient`; use their
   usage fields, not local estimates.
4. Run the exact vs augmented graph comparison inside the CI corpus with
   density matched or density reported as a covariate.
5. Implement the Azure-backed tool surface and verify it against the same
   contract tests; keep it out of the pilot path.
6. Add bootstrap intervals per corpus and a recall-vs-hop-count curve; report
   the verdict and cost, not a single “X is better” number.
