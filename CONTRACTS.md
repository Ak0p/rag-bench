# Contracts

These are the frozen interfaces. Everything else consumes them. If a field
changes, this file changes in the same commit.

## 1. Corpus artefacts

All paths are JSONL (one JSON object per line, UTF-8, LF, 1-based inclusive
line numbers). The generated copies live under `data/processed/<corpus>/`.

### `docs.jsonl`

| field | type | meaning |
|---|---|---|
| `doc_id` | string | stable ID: `<repo>@<commit[:12]>:<path>` |
| `repo` | string | e.g. `gitlab-ci-utils/gitlab-ci-templates` |
| `commit` | string | full pinned commit SHA |
| `path` | string | path inside the repository |
| `text` | string | file text, LF-normalised, verbatim otherwise |

The CI fixture's document boundary is the committed YAML files (`.yml`/`.yaml`);
READMEs and images are not part of the CI index. A full collector may widen this
boundary, but it keeps the same schema.

### `chunks.jsonl`

`chunks.jsonl` is the main grid for the corpus (`per_job` for CI,
`line_window` for text). Every chunker also has
`chunks_<chunker>.jsonl` (`chunks_per_job.jsonl`,
`chunks_line_window.jsonl`).

| field | type | meaning |
|---|---|---|
| `chunk_id` | string | `<doc_id>#L<start>-L<end>` |
| `doc_id` | string | owner document |
| `start_line` | integer | 1-based inclusive |
| `end_line` | integer | 1-based inclusive |
| `text` | string | exact source slice |
| `meta` | object | at least `chunker`, `n_tokens`; also `kind`, `name`, `repo`, `path` |

`per_job` emits one chunk per top-level YAML block: jobs, templates, and the
file-level `include`/`variables`/`stages`/`default`/`workflow` blocks. The
config blocks are included deliberately so graph edges for `include:` and
global variables have chunk-level citations. `line_window` is 40 lines with a
30-line stride by default.

### `queries.jsonl`

| field | type | meaning |
|---|---|---|
| `qid` | string | query ID |
| `question` | string | natural-language question |
| `answer` | string | gold answer, authored before any run |
| `hop_count` | integer | expected number of joins |
| `category` | string | e.g. `include_chain`, `needs`, `artifact`, `multi_hop` |
| `gold_spans` | array | `[{doc_id, start_line, end_line}, …]` |

Gold evidence is **source line spans**, never chunk IDs. The harness maps spans
to the chunker under test with overlap ≥ 1 line. A gold span that maps to zero
chunks is a build error.

### `graph_<variant>.json`

```json
{
  "variant": "exact",
  "nodes": [
    {"id": "job:doc#...:npm_install", "kind": "job", "name": "npm_install",
     "source": {"doc_id": "...", "start_line": 7, "end_line": 24},
     "meta": {"repo": "...", "path": "..."}}
  ],
  "edges": [
    {"src": "job:...", "dst": "job:...", "kind": "needs",
     "source": {"doc_id": "...", "start_line": 38, "end_line": 38},
     "meta": {}}
  ],
  "stats": {
    "node_count": 539, "edge_count": 831, "mean_degree": 3.083488,
    "clustering_coefficient": 0.092104,
    "edge_kinds": {"include": 131, "...": 0}
  },
  "index_cost_tokens": 0,
  "unresolved": []
}
```

Node schema: `id, kind, name, source{doc_id,start_line,end_line}, meta{}`.
Edge schema: `src, dst, kind, source{...}, meta{}`.
`kind` for edges is exactly one of:

```
include | extends | reference | needs | stage | variable | artifact | trigger | semantic_similar
```

`dependencies:` is recorded as a `needs` edge with
`meta.relation = "dependencies"` because the edge-kind set is closed.

### `graph_<variant>.parquet`

One table, one row per node or edge:

| column | type | node | edge |
|---|---|---|---|
| `record_type` | string | `node` | `edge` |
| `id` | string | node id | null |
| `kind` | string | node kind | edge kind |
| `name` | string | node name | null |
| `doc_id` | string | source doc | source doc |
| `start_line` | int64 | source start | source start |
| `end_line` | int64 | source end | source end |
| `src` | string | null | source node |
| `dst` | string | null | destination node |
| `meta_json` | string | JSON object | JSON object |

## 2. Result row

One row per `(corpus, arm, chunker, qid, seed)`. Written by
`eval/harness.py`; never hand-built.

| column | type | meaning |
|---|---|---|
| `corpus` | string | corpus name |
| `arm` | string | `bm25`, `a`, `b`, `c`, `d`, `s` |
| `qid` | string | query ID |
| `seed` | int | seed |
| `chunker` | string | `per_job` or `line_window` |
| `graph_variant` | string | `exact` or `augmented` (used by C/D/S) |
| `recall@5` | float | gold chunk recall of first 5 ordered union citations |
| `recall@10` | float | gold chunk recall of first 10 ordered union citations |
| `recall@budget` | float | gold chunk recall of **all** citations returned within budget |
| `recall_of_cited` | float | gold chunk recall of citations the agent placed in the final answer |
| `mrr` | float | first relevant rank in the ordered union |
| `ndcg` | float | binary nDCG@10 over the ordered union |
| `answer` | string | generated answer, `CITED:` line stripped |
| `f1` | float | token F1 against the authored gold answer |
| `acc` | float | exact match after case/punctuation normalisation |
| `prompt_tokens` | int | LLM usage `prompt_tokens` (mock: local tokenizer) |
| `completion_tokens` | int | LLM usage `completion_tokens` (mock: local tokenizer) |
| `server_tokens` | int | sum of `stats.tokens` from every tool call |
| `index_cost_tokens` | int | measured index-build tokens for this arm/chunker/variant |
| `index_cost_seconds` | float | measured index-build seconds |
| `latency_ms` | float | wall-clock around the arm run |
| `tool_calls` | int | number of tool calls actually executed |
| `stop_reason` | string | `final`, `budget_exhausted`, `max_tool_calls`, `error` |

Metric semantics:

- **Ordered union**: citations are accumulated in tool-call order, de-duplicated
  by `chunk_id`, first occurrence wins.
- `recall@budget` answers “what did the arm see within its budget?”;
  `recall_of_cited` answers “what did the agent actually use?”. Agentic arms must
  report both, otherwise they look better than they are.
- `index_cost_tokens` is 0 for exact graph builds and BM25; it is the measured
  embedding token count for flat indexes and augmented graphs. The pilot uses
  the fixture embedder's local tokenizer. TEI/Ollama also use the documented
  local estimate because they do not return usage; OpenAI uses
  `usage.prompt_tokens` from the embeddings response and raises if that field
  is missing.

## 3. MCP tool contract

Both the local reference server and the production server must satisfy this.
Every tool returns `stats: {tokens: int, took_ms: int}` (graph tools also return
`hops_used`). `tokens` is **server-side** LLM usage; the harness adds it to
`server_tokens`.

### `search(query, k=10, filter=null)`

```json
{
  "citations": [{"chunk_id": "...", "doc_id": "...", "start_line": 1,
                 "end_line": 2, "score": 0.7}],
  "context": "string",
  "stats": {"tokens": 0, "took_ms": 0.0}
}
```

`filter` supports `repo`, `path` (glob), `kind` (`job`, `template`, `config`).

### `graph_search(query, budget_tokens, k=10)`

```json
{
  "citations": [Citation],
  "nodes": ["node-id", "..."],
  "context": "string",
  "stats": {"tokens": 0, "took_ms": 0.0, "hops_used": 1}
}
```

Seeds from the question, then expands one hop. The `budget_tokens` argument
bounds the rendered context; citations remain chunk-level.

### `expand(node_ids, hops=1, edge_types=null, budget_tokens)`

```json
{
  "citations": [Citation],
  "nodes": [Node],
  "edges": [Edge],
  "context": "string",
  "stats": {"tokens": 0, "took_ms": 0.0, "hops_used": 1}
}
```

### `resolve(anchor, kind)`

`kind` ∈ `job | include | template | variable`.

```json
{
  "record": {"id": "...", "kind": "job", "name": "...", "source": {}, "meta": {}},
  "chain": [{"node_id": "...", "via": null, "detail": "job"},
            {"node_id": "...", "via": "needs", "detail": "..."}],
  "citations": [Citation],
  "stats": {"tokens": 0, "took_ms": 0.0}
}
```

### `fetch(citation_ids)`

```json
{
  "documents": [{"chunk_id": "...", "doc_id": "...", "start_line": 1,
                 "end_line": 2, "score": 0.0, "text": "..."}],
  "stats": {"tokens": 0, "took_ms": 0.0}
}
```

Unknown citation IDs are an error. The server never substitutes a nearby chunk.

## 4. Invariants

1. **Gold evidence is source spans, never chunk IDs.** The harness maps spans to
   the chunker under test with overlap ≥ 1 line. Swapping chunkers cannot
   change the gold definition.
2. **Every tool returns chunk-level citations** `{chunk_id, doc_id,
   start_line, end_line, score}`. Graph nodes carry source spans from day one;
   graph citations enter the same ID space as flat citations.
3. **`recall@budget` and `recall_of_cited` are both reported.** The former is
   the union of citations returned within the call budget; the latter is only
   what the agent placed in the final context.
4. **Server tokens count.** A single tool call may spend LLM tokens; the server
   reports `stats.tokens` and the row adds it to `server_tokens`.
5. **Every row is written from the run.** No metric, token count or timing is
   invented or hand-entered.

## 5. Budget and stop semantics

- `AgentLoop` exposes exactly the arm's tool surface.
- `max_tool_calls` is hard: a tool call is not executed once the count reaches
  the budget.
- After the budget is exhausted the loop makes one final LLM call with
  `tools=None`; a normal answer there is `budget_exhausted`, not a hidden extra
  tool call.
- `tool_calls` in the row equals the number of executed calls and the length of
  the loop trace.
- A/B/C/D differ only in `(tools, max_tool_calls)`. The system prompt and stop
  condition are shared.

## 6. Decisions made in this skeleton

These are the places where the specification left a choice; all are visible in
code and tests.

- **`per_job` also chunks file-level config blocks.** Otherwise an `include:`
  edge or a global variable has no chunk to cite, violating invariant 2.
- **The CI document boundary is committed YAML files.** The fixture collector
  fetches `.yml`/`.yaml` blobs only; READMEs and images are not part of the CI
  index. A full collector may widen this, but it must keep the same schemas.
- **`dependencies:` maps to the `needs` edge kind** with
  `meta.relation="dependencies"`, because the edge-kind set is frozen.
- **`resolve` is deterministic and LLM-free.** It is the S baseline; it is not
  an agent arm.
- **S is CI-only in the pilot.** A text document has no job/include/template/
  variable to resolve, and the contract for `resolve` is CI-shaped.
- **Unresolved `local`/`project` includes fail the build.** Unresolved
  `template`/`component`/`remote` includes are written to
  `include_unresolved.jsonl` and reported; the fixture has four GitLab-provided
  `template:` includes that are not vendored.
- **Graph variants are selected by config**, and both `graph_exact.*` and
  `graph_augmented.*` are written for every corpus. The result row records which
  variant C/D/S used.
- **`semantic_similar` density is controlled** by `graph.semantic_threshold`
  and `graph.semantic_top_k`; the run stats record edge count, mean degree and
  clustering coefficient per variant.

## 7. Stubs fail loudly

`QdrantBackend`, `MultiHopRAG` loader, `GraphRAG-Bench` loader,
`AzureSearchToolSurface`, and LLM-inferred concept edges raise
`NotImplementedError` at construction or first call. They never return an empty
index or an empty edge list.
