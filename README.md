# cited

Question answering over a company's internal documents, with sources you can check. Documents are
chunked into Qdrant, retrieved with dense and BM25 search fused by reciprocal rank fusion, and
reranked by a cross-encoder. An LLM then writes an answer in which every sentence quotes its source.
The demo corpus is PostHog's public handbook.

Three things separate it from a toy:

- **Hybrid retrieval, measured.** Dense, BM25, hybrid and hybrid-plus-rerank are scored on a golden
  set of 51 questions, and CI fails if the default mode regresses against a committed baseline.
- **Verified citations.** Every quote the model returns is checked against the text of the chunk it
  cites. A sentence without a valid quote is removed from the answer and reported separately.
- **It abstains.** If retrieval is weak, or the model says the sources are insufficient, or nothing
  survives verification, the API returns no answer and says why.

## Architecture

```mermaid
flowchart LR
    subgraph ingest["Ingest (CLI, idempotent)"]
        D[md / mdx / html / pdf] --> C[chunk by heading] --> E[dense + BM25 vectors] --> Q[(Qdrant)]
    end
    subgraph query["Query (POST /ask)"]
        K[X-API-Key] --> G[group filter]
        G --> H[dense + BM25 prefetch, RRF]
        Q --> H
        H --> R[cross-encoder rerank]
        R -->|best score below threshold| A[abstain]
        R --> L[LLM, forced tool call]
        L --> V[verify quotes]
        V --> O[answer, citations, dropped sentences]
    end
```

- **Qdrant does the fusion.** Dense and BM25 vectors live in one collection and one Query API call
  does prefetch plus RRF, so there is no second index to keep in sync.
- **Reranker chosen by eval, not by size.** A tiny cross-encoder at 20 candidates met the latency
  budget on CPU; the bigger models did not (see Reranker choice).
- **Access control is a filter inside the query.** The key's groups are applied in every Qdrant
  prefetch, so unreadable text never reaches the reranker or the LLM.
- **Verification is a string check.** Quotes are matched against the chunk text after normalising
  case, whitespace, quote style, dashes and markdown emphasis, with a 90 fuzzy-match fallback and a
  three-word minimum. It is cheap, deterministic and testable without a model.
- **Abstention happens before the LLM** when the best rerank score is below a threshold, which saves
  the call and the tokens.
- **Ingestion is a CLI, not an endpoint.** The API has no write surface. Re-running ingest skips
  unchanged files by content hash.
- **No streaming.** Verification needs the whole answer first.
- **Few moving parts.** Two containers in development, three in production, no framework beyond
  FastAPI. [docs/PLAN.md](docs/PLAN.md) has the full set of decisions.

## Results

### Retrieval eval

`cited eval retrieval` scores each search mode on 51 questions (43 answerable, 8 that the corpus
does not answer) written against the 400-odd documents of the vendored handbook. Answerable
questions are paraphrased rather than quoted, and each lists every file that answers it. Metrics are
computed over the answerable questions and count distinct source files, not chunks. CI runs it
against real models and fails if `hybrid_rerank` hit@6 or MRR drops more than 0.03 below
`eval/baseline.json`.

| mode | hit@1 | hit@3 | hit@6 | MRR | p50 latency (ms) |
|---|---|---|---|---|---|
| dense | 0.791 | 0.907 | 0.953 | 0.857 | 7 |
| bm25 | 0.698 | 0.884 | 0.907 | 0.795 | 1 |
| hybrid | 0.837 | 0.953 | 1.000 | 0.901 | 7 |
| hybrid_rerank | 0.837 | 0.930 | 0.977 | 0.890 | 762 |

- `dense`: cosine similarity on `bge-small-en-v1.5` embeddings.
- `bm25`: sparse BM25 scoring inside Qdrant.
- `hybrid`: dense and BM25 candidates fused with reciprocal rank fusion.
- `hybrid_rerank`: the top 20 hybrid candidates re-scored by the `jina-reranker-v1-tiny-en`
  cross-encoder.

`hybrid` reaches 1.0 at hit@6, so it is at ceiling on this set and only hit@1 and MRR discriminate.
One question moves hit@k by 0.023, and `hybrid` hit@1 varied between 0.814 and 0.860 across CI runs,
so treat differences of a question or two as noise. Latencies are from a 4-vCPU GitHub-hosted runner.

### Reranker choice

The first default, `bge-reranker-base` with 30 candidates, took 17 to 19 s per query on the runner.
Scoring 30 chunks (about 200 words each, up to 330) took 6 to 9 s with it regardless of batch size or
thread count, against 1 to 1.5 s for MiniLM-L6. Each config below was run in one CI job against the
same index; `hybrid` in that run scored MRR 0.890.

| reranker | candidate_k | hit@1 | hit@6 | MRR | p50 (ms) |
|---|---|---|---|---|---|
| bge-reranker-base | 30 | 0.860 | 0.953 | 0.907 | 18618 |
| ms-marco-MiniLM-L-12-v2 | 30 | 0.814 | 0.930 | 0.859 | 2788 |
| ms-marco-MiniLM-L-6-v2 | 30 | 0.837 | 0.977 | 0.886 | 1430 |
| ms-marco-MiniLM-L-6-v2 | 20 | 0.837 | 0.977 | 0.886 | 927 |
| jina-reranker-v1-tiny-en | 30 | 0.837 | 0.977 | 0.890 | 1263 |
| jina-reranker-v1-tiny-en | 20 | 0.837 | 0.977 | 0.890 | 798 |

The rule was the fastest config under 1500 ms p50 with MRR within 0.02 of `hybrid`.
`jina-reranker-v1-tiny-en` at 20 candidates is the fastest that qualifies. It is not better than
`hybrid` on this set and misses one question `hybrid` finds. The first row comes from an earlier run
in which `hybrid` scored MRR 0.914 with 30 candidates.

### Abstention threshold

If the best rerank score is below `MIN_RERANK_SCORE` the API abstains without calling the LLM. The
default, -0.12, comes from the CI retrieval run: top `hybrid_rerank` scores of answerable questions
ranged from -0.31 to 2.71 (median 1.78), and the 8 unanswerable ones scored -0.59, -0.48, -0.04,
0.14, 0.21, 0.83, 1.04 and 1.35. The highest threshold that keeps 95% of answerable questions (41 of
43) catches only 2 of 8 unanswerable ones, so the distributions overlap heavily and most abstentions
rely on the LLM's `insufficient_evidence`. CI prints these numbers in the retrieval step summary;
re-derive the threshold if the reranker or corpus changes.

### Answer eval

Results pending. It needs an API key and costs money, so it is not run in CI. Run it with your key:

```sh
docker compose run --rm -e ANTHROPIC_API_KEY api cited eval answer
```

It answers every golden question with the real LLM and writes `eval/results/answer.json`: answered
rate on answerable questions, correct-abstention rate on unanswerable ones, citation validity (valid
citations over all the LLM produced, before dropping), share of answers with a dropped sentence,
source hit (a cited chunk comes from an expected file, over answered answerable questions) and
p50/p95 latency.

## Limitations

- **The verifier proves a quote exists in the cited chunk, not that the sentence follows from it.**
  Catching a misleading paraphrase of a real quote would need an entailment model, which is out of
  scope.
- **The abstention threshold is weak on this set.** The score distributions of answerable and
  unanswerable questions overlap, so most abstentions depend on the LLM declining to answer.
- **The golden set is small and near ceiling.** 43 answerable questions, written by the author
  against one corpus. Retrieval differences of one or two questions are noise.
- **No streaming.** The full answer has to be verified before anything is shown.
- **Latency figures are CPU-only.** They come from a 4-vCPU CI runner; the reranker dominates, and
  `/ask` adds the LLM call on top.
- **Single process.** One uvicorn worker, because each worker would load its own copy of every model.
  Scale by running more containers behind the proxy.

## Quickstart

Requires Docker and [uv](https://docs.astral.sh/uv/).

```sh
cp .env.example .env              # set ANTHROPIC_API_KEY to enable /ask
make up                           # api on :8000, qdrant on 127.0.0.1:6333
docker compose run --rm api cited ingest /corpus/posthog-handbook
curl localhost:8000/readyz
```

The dev compose file sets `ALLOW_ANONYMOUS=true`, so no API key is needed locally. Open
`http://localhost:8000/` for the demo page. `make down` stops everything.

## API

Add `-H 'X-API-Key: <key>'` to every request when `API_KEYS` is set (always, in production).

```sh
curl -X POST localhost:8000/search \
  -H 'Content-Type: application/json' -H "X-API-Key: $KEY" \
  -d '{"query": "monthly Brex spend cap", "top_k": 3}'

curl -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' -H "X-API-Key: $KEY" \
  -d '{"question": "What percentage does the company match on 401k contributions?"}'
```

`/search` takes `query`, optional `top_k` (1 to 20) and optional `mode` (`dense`, `bm25`, `hybrid`,
`hybrid_rerank`, the default) and returns `hits` and `timings_ms`. `/ask` returns:

```json
{
  "answer": "... [1]",
  "citations": [{"n": 1, "title": "...", "source_path": "...", "url": "...",
                 "heading_path": ["..."], "page": null, "quote": "...", "chunk_id": "..."}],
  "abstained": false,
  "abstain_reason": null,
  "dropped_sentences": [{"text": "...", "reasons": ["quote_not_found"]}],
  "request_id": "...",
  "timings_ms": {"retrieve": 0, "generate": 0, "verify": 0}
}
```

`abstain_reason` is one of `low_retrieval_score`, `llm_insufficient_evidence`,
`no_supported_sentences` or `malformed_llm_output`. `/ask` returns 503 `llm_unavailable` until
`ANTHROPIC_API_KEY` is set; `/search` works without it. `GET /healthz` is liveness, `GET /readyz`
checks that Qdrant is reachable and the collection exists.

## Configuration

Settings are read from the environment or `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `QDRANT_URL` | `http://qdrant:6333` | Qdrant endpoint |
| `QDRANT_API_KEY` | unset | Qdrant API key; compose requires it |
| `COLLECTION` | `chunks` | Qdrant collection name |
| `DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed dense model |
| `SPARSE_MODEL` | `Qdrant/bm25` | fastembed sparse model |
| `RERANKER_MODEL` | `jinaai/jina-reranker-v1-tiny-en` | fastembed cross-encoder |
| `MODEL_CACHE_DIR` | unset | Model cache; `/models` in the image |
| `EMBED_BATCH_SIZE` | `64` | Embedding batch size during ingest |
| `ONNX_THREADS` | unset | ONNX threads per model; unset uses every core |
| `URL_BASE` | empty | Citation links are `URL_BASE/path` without extension; empty means no links |
| `CHUNK_MAX_WORDS` | `350` | Sections over this are split |
| `CHUNK_TARGET_WORDS` | `250` | Target size of split pieces |
| `CHUNK_MIN_WORDS` | `20` | Smaller chunks are merged into a neighbour |
| `CANDIDATE_K` | `20` | Candidates per vector type, and the number reranked |
| `TOP_K` | `6` | Hits returned after reranking |
| `ANTHROPIC_API_KEY` | unset | Enables `/ask` |
| `LLM_MODEL` | `claude-sonnet-5-5` | Model used for answers |
| `LLM_MAX_TOKENS` | `2048` | Output token limit |
| `LLM_TIMEOUT_S` | `30` | Per-attempt LLM timeout |
| `LLM_MAX_RETRIES` | `2` | SDK retries before returning 503 |
| `MIN_RERANK_SCORE` | `-0.12` | Abstain without calling the LLM below this best score |
| `API_KEYS` | unset | JSON object mapping each key to its groups |
| `ALLOW_ANONYMOUS` | `false` | Start without `API_KEYS`; development only |
| `EXPOSE_DOCS` | `false` | Serve `/docs`, `/redoc` and `/openapi.json` |
| `MAX_CONCURRENT_REQUESTS` | `4` | Searches and answers running at once; compose sets 2 |
| `QUEUE_TIMEOUT_S` | `10` | Wait for a slot before 503 `busy` |

`DOMAIN` is read only by `compose.prod.yaml` and the Caddyfile.

## Security

`/search` and `/ask` require an `X-API-Key` header. `API_KEYS` is a JSON object mapping each key to
the groups it may read, for example `{"k1": ["all"], "k2": ["finance"]}`. A chunk is returned only if
one of the key's groups is in its `allowed_groups`. Documents default to `["all"]` and every
authenticated key implicitly includes `all`, so `all` means any authenticated caller and restricted
documents need their own group. A missing or unknown key gets 401. `/healthz`, `/readyz`, the demo
page and its static files are public.

Keys are held as SHA-256 digests and compared against every configured digest with
`hmac.compare_digest`. They are never logged; the access log carries the first 8 hex characters of
the digest. Invalid `API_KEYS`, or groups that are not non-empty lists of strings, stop the app at
startup, and so does an unset `API_KEYS` without `ALLOW_ANONYMOUS=true`.

Errors share one JSON shape, `{"error", "detail", "request_id"}`: 401 `unauthorized`, 422
`validation_error`, 503 `index_unavailable`, 503 `llm_unavailable` (with `Retry-After` on rate
limits), 503 `busy` and 500 `internal`. Tracebacks are logged, never returned. Every response
carries `X-Request-ID`.

Inference is CPU-bound, so at most `MAX_CONCURRENT_REQUESTS` run at once and the rest wait
`QUEUE_TIMEOUT_S` before getting 503. Queries are limited to 1000 characters, and Caddy limits
request bodies to 16 KB. In compose the api has a read-only root filesystem and the containers have
memory and CPU limits that fit a 4 GB VM. The demo page is served with `default-src 'self'` and renders
all model and document text with `textContent`.

Not included on purpose: per-key rate limiting (the concurrency cap protects the CPU; abuse control
belongs at the proxy), OAuth or JWT (static keys are enough here), metrics and tracing (structured
logs with request ids cover v1) and a database (keys come from the environment, so rotating one is a
redeploy).

## Development

```sh
make install   # uv sync
make test      # unit tests, no network
make lint      # ruff check and format --check
make fmt       # apply fixes
```

Integration tests need a running Qdrant and real models: `QDRANT_URL=http://localhost:6333 uv run
pytest -m integration`. Retrieval eval, after ingesting into a local Qdrant:

```sh
uv run cited eval retrieval --baseline eval/baseline.json
```

CI runs lint, unit and integration tests, the retrieval eval gate, and a Docker job that builds the
images, ingests, queries, and validates the production compose overlay.

## Deploy

One VM, Docker Compose, Caddy for TLS: see [docs/DEPLOY.md](docs/DEPLOY.md).

## Corpus and license

The demo corpus is PostHog's public handbook (`contents/handbook` of
[PostHog/posthog.com](https://github.com/PostHog/posthog.com)), vendored unmodified in
`corpus/posthog-handbook/` under its MIT license; the upstream commit is recorded in
`corpus/posthog-handbook/SOURCE.md`. The code is MIT licensed, see `LICENSE`. This project is not
affiliated with PostHog.
