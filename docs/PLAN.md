# cited — build plan

Production RAG over a company's internal docs with hybrid retrieval, reranking and
**verified** citations. This file is the source of truth for scope and decisions.
If code disagrees with this file, one of them is wrong — fix it in the same PR.

## Principles

- Boring, few moving parts. Two containers in dev (`api`, `qdrant`), three in prod (`+ caddy`).
- No LangChain / LlamaIndex / agent frameworks / Postgres / Kubernetes / React.
- Every claim about quality is backed by the eval harness, not vibes.
- Unit tests never touch the network: fake embedder, fake LLM, in-memory Qdrant (`QdrantClient(":memory:")`).
- Real models + real Qdrant run in Docker and in CI.

## Stack (decided — don't relitigate in PRs)

| Concern | Choice | Why |
|---|---|---|
| Language / deps | Python 3.12, `uv`, `pyproject.toml` + `uv.lock` | fast, reproducible |
| API | FastAPI + uvicorn | |
| Vector store | Qdrant (server in Docker, `:memory:` in tests) | native dense + sparse + RRF fusion + payload filters |
| Dense embeddings | `fastembed`, `BAAI/bge-small-en-v1.5` (384d) | CPU, no API key |
| Sparse / BM25 | `fastembed` `Qdrant/bm25` sparse vectors, collection uses `Modifier.IDF` | BM25 inside Qdrant, no second index |
| Fusion | Qdrant Query API, `prefetch` dense + sparse → `Fusion.RRF` | |
| Reranker | `fastembed` `TextCrossEncoder`, `jinaai/jina-reranker-v1-tiny-en` | chosen by eval, see README |
| LLM | Anthropic SDK, `claude-sonnet-5-5` (configurable) | structured output via tool use |
| Fuzzy quote match | `rapidfuzz` | |
| Parsing | `python-frontmatter`, `markdownify` (HTML), `pypdf` (PDF, page-level) | avoid AGPL PyMuPDF |
| CLI | `typer` | |
| Logging | `structlog` JSON | |
| Lint / test | `ruff` (lint + format), `pytest` | |
| Prod | Docker Compose + Caddy (auto TLS) on one VM | |

## Corpus

PostHog's public company handbook (`contents/handbook` of `PostHog/posthog.com`, MIT for that
folder), vendored at `corpus/posthog-handbook/` with its LICENSE and the upstream commit SHA in
`corpus/posthog-handbook/SOURCE.md`. Vendored so eval is reproducible and CI is deterministic.
~400 `.md`/`.mdx` files with frontmatter.

## Layout

```
src/cited/
  config.py            # pydantic-settings, single Settings object
  logging.py
  main.py              # FastAPI app factory: create_app(settings) -> FastAPI
  api/                 # routers + request/response schemas, auth, error mapping, middleware
  static/              # demo page: index.html, app.js, app.css (no build step)
  ingest/              # loaders.py, chunker.py, pipeline.py
  retrieval/           # embed.py (protocols + fastembed impls), store.py (Qdrant), search.py, rerank.py
  generation/          # llm.py, prompt.py, citations.py (verifier), answer.py
  eval/                # questions.py, metrics.py, run.py (retrieval), answer.py
  cli.py               # `cited ingest`, `cited eval`
tests/unit/  tests/integration/
eval/questions.jsonl   # golden set
corpus/posthog-handbook/
Dockerfile  compose.yaml  compose.prod.yaml  Caddyfile  Makefile  .env.example
.github/workflows/ci.yml
```

## Data model (Qdrant collection `chunks`)

Point id: `uuid5(NAMESPACE, f"{doc_id}:{chunk_index}")`.
Vectors: `dense` (384, cosine), `bm25` (sparse, IDF modifier).
Payload:

```
doc_id         str   sha1 of path relative to corpus root
source_path    str   relative path
title          str   frontmatter title, else first H1, else filename
url            str?  frontmatter/derived URL if any
heading_path   list[str]  e.g. ["Engineering", "On-call"]
chunk_index    int
text           str   raw chunk text (what quotes are verified against)
page           int?  PDFs only
content_hash   str   sha256 of the whole source file
allowed_groups list[str]  default ["all"]
```

Payload indexes: `doc_id` (keyword), `allowed_groups` (keyword).
What gets embedded is `f"{title}\n{' > '.join(heading_path)}\n\n{text}"` (contextual header);
`text` stays raw for verification.

## Chunking

1. Strip frontmatter (keep fields), strip MDX imports/JSX component lines, keep code blocks intact.
2. Split by markdown headings (H1–H4) into sections carrying `heading_path`.
3. Sections over `max_words` (default 350) split on paragraph boundaries, then sentences; target
   ~250 words. Overlap: carry the last sentence of the previous piece (small, deliberate).
4. Drop chunks under `min_words` (default 20) by merging into neighbour.
5. PDFs: one section per page, then step 3. HTML → markdown via `markdownify`, then markdown path.

## Retrieval

`search(query, groups, mode, top_k)` where `mode ∈ {dense, bm25, hybrid, hybrid_rerank}` (default
`hybrid_rerank`). Hybrid: prefetch `candidate_k=20` dense + 20 sparse, RRF, take 20, rerank,
return `top_k=6`. Filter `allowed_groups ∈ groups` is applied in every prefetch.

## Answering + citation verification

1. Retrieve. If best rerank score < `min_rerank_score` → abstain **without calling the LLM**.
2. Prompt the LLM with sources labelled `S1..Sk`. Force a tool call returning:
   ```json
   {"insufficient_evidence": false,
    "sentences": [{"text": "...", "citations": [{"source": "S2", "quote": "verbatim span"}]}]}
   ```
3. Verify each citation: source id must exist in the provided set; normalized quote (casefold,
   collapse whitespace, normalize quotes/dashes/markdown emphasis) must be a substring of the
   normalized chunk text, else `rapidfuzz.fuzz.partial_ratio >= 90`. Quotes under three words are
   rejected.
4. A sentence with zero valid citations is dropped and reported in `dropped_sentences`.
   If nothing survives, or `insufficient_evidence` → abstain.
5. Response: `answer` (sentences joined with `[n]` markers), `citations[]` (n, title, source_path,
   url, heading_path, page, quote, chunk_id), `abstained`, `abstain_reason`
   (`low_retrieval_score`, `llm_insufficient_evidence`, `no_supported_sentences` or
   `malformed_llm_output`), `dropped_sentences` (`{text, reasons}`), `request_id`, `timings_ms`.

No streaming in v1 — verification needs the full answer. Deliberate.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/healthz` | liveness, no deps |
| GET | `/readyz` | Qdrant reachable + collection exists |
| POST | `/search` | `{query, top_k?, mode?}` → `{hits, timings_ms}` (debug/eval) |
| POST | `/ask` | `{question}` → answer contract above |
| GET | `/` | demo page; its assets are served from `/static`. Public, with a strict CSP |

Auth: `X-API-Key` header; `API_KEYS` env is JSON `{"key": ["group", ...]}`. A key's groups drive
the `allowed_groups` filter, and every key implicitly includes `all`, so `all` means any
authenticated caller. `/healthz`, `/readyz`, `/` and `/static` are public. With `API_KEYS` unset the
app refuses to start unless `ALLOW_ANONYMOUS=true` (dev only). Errors share one JSON shape,
`{error, detail?, request_id}`; `/ask` returns 503 `llm_unavailable` until `ANTHROPIC_API_KEY` is set.
`/docs` is off unless `EXPOSE_DOCS=true`. README's Security section documents the rest.

Ingestion is a CLI, not an endpoint (no write surface on the API):
`docker compose run --rm api cited ingest /corpus/posthog-handbook [--prune]` (the corpus root,
so `source_path` is relative to the handbook and URLs derive from it). Idempotent: unchanged
`content_hash` → skip; changed → delete by `doc_id` then upsert; `--prune` removes docs whose
files are gone.

## Eval

`eval/questions.jsonl`: `{id, question, expected_sources: [source_path...], answerable: bool}`.
~50 questions written against the vendored corpus, ~8 unanswerable.

- Retrieval: hit@1/3/6 and MRR per mode (`dense`, `bm25`, `hybrid`, `hybrid_rerank`). Runs in CI;
  fails if `hybrid_rerank` hit@6 drops below committed baseline minus 0.03.
- Answer (needs `ANTHROPIC_API_KEY`, run locally, not in CI): citation validity rate, answered
  rate on answerable, correct-abstention rate on unanswerable, p50/p95 latency.
- Results written to `eval/results/` (gitignored); the baseline table lives in README.

## PR stack

Each PR branches from the previous one. Each must pass CI and leave `main`-able code.

1. `pr/01-skeleton` — this plan, pyproject/uv, settings, logging, app factory, `/healthz`,
   Dockerfile (multi-stage, non-root), compose (api + qdrant), Makefile, ruff, pytest, CI, `.env.example`.
2. `pr/02-ingestion` — vendored corpus, loaders, chunker, embedder protocols + fastembed impls,
   Qdrant store (collection bootstrap, upsert, delete-by-doc), idempotent pipeline, `cited ingest`, `/readyz`.
3. `pr/03-retrieval` — search modes, RRF, reranker, `/search`.
4. `pr/04-eval` — golden set, metrics, `cited eval retrieval`, CI retrieval gate, baseline in README.
5. `pr/05-answer` — LLM client, prompt, tool schema, verifier, abstention, `/ask`, `cited eval answer`.
6. `pr/06-hardening` — API-key auth + group filtering, LLM timeout/retry, request-id middleware,
   error handling, container healthchecks, resource limits.
7. `pr/07-ship` — static demo page, `compose.prod.yaml` + Caddy, `docs/DEPLOY.md`, README
   (architecture, eval table, run/deploy instructions).

## Explicitly out of scope (v1)

Streaming, chat history / multi-turn, OCR, connectors to Confluence/Drive, a frontend framework,
multiple LLM providers, query rewriting / HyDE, NLI-based verification. Add only if eval says so.
