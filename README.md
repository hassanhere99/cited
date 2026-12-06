# cited

Production RAG over a company's internal docs: hybrid retrieval, reranking, and verified citations.

Work in progress. Quickstart:

```sh
cp .env.example .env
make install test
make up
curl localhost:8000/healthz
make down
```

Compose requires `QDRANT_API_KEY` (set in `.env`) and runs the api with `ALLOW_ANONYMOUS=true`, so a local stack needs no API key.

## Retrieval eval

`cited eval retrieval` scores each search mode on a golden set of 51 questions (43 answerable, 8 that the corpus does not answer) written against the 400-odd documents of the vendored PostHog handbook. Answerable questions are paraphrased rather than quoted, and each lists every file that answers it. Metrics are computed over the answerable questions, counting distinct source files rather than chunks. CI runs it against real models and fails if `hybrid_rerank` hit@6 or MRR drops more than 0.03 below `eval/baseline.json`.

| mode | hit@1 | hit@3 | hit@6 | MRR | p50 latency (ms) |
|---|---|---|---|---|---|
| dense | 0.791 | 0.907 | 0.953 | 0.857 | 7 |
| bm25 | 0.698 | 0.884 | 0.907 | 0.795 | 1 |
| hybrid | 0.837 | 0.953 | 1.000 | 0.901 | 7 |
| hybrid_rerank | 0.837 | 0.930 | 0.977 | 0.890 | 762 |

- `dense`: cosine similarity on `bge-small-en-v1.5` embeddings.
- `bm25`: sparse BM25 scoring inside Qdrant.
- `hybrid`: dense and BM25 candidates fused with reciprocal rank fusion.
- `hybrid_rerank`: the top 20 hybrid candidates re-scored by the `jina-reranker-v1-tiny-en` cross-encoder.

`hybrid` reaches 1.0 at hit@6 on this set, so it is near ceiling and cannot show improvement there; hit@1 and MRR are the metrics that discriminate. With 43 answerable questions one question moves hit@k by 0.023, and `hybrid` hit@1 varied between 0.814 and 0.860 across CI runs, so treat differences of a question or two as noise. Latencies are from a 4-vCPU GitHub-hosted runner.

### Reranker choice

The first default, `bge-reranker-base` with 30 candidates, took 17 to 19 s per query on the runner. Time goes into the model itself: scoring 30 chunks (about 200 words each, up to 330) took 6 to 9 s with it regardless of batch size or thread count, against 1 to 1.5 s for MiniLM-L6. Each config below was run in one CI job against the same index; `hybrid` in that run scored MRR 0.890.

| reranker | candidate_k | hit@1 | hit@6 | MRR | p50 (ms) |
|---|---|---|---|---|---|
| bge-reranker-base | 30 | 0.860 | 0.953 | 0.907 | 18618 |
| ms-marco-MiniLM-L-12-v2 | 30 | 0.814 | 0.930 | 0.859 | 2788 |
| ms-marco-MiniLM-L-6-v2 | 30 | 0.837 | 0.977 | 0.886 | 1430 |
| ms-marco-MiniLM-L-6-v2 | 20 | 0.837 | 0.977 | 0.886 | 927 |
| jina-reranker-v1-tiny-en | 30 | 0.837 | 0.977 | 0.890 | 1263 |
| jina-reranker-v1-tiny-en | 20 | 0.837 | 0.977 | 0.890 | 798 |

The rule was the fastest config under 1500 ms p50 with MRR within 0.02 of `hybrid`, and `jina-reranker-v1-tiny-en` at 20 candidates is the fastest that qualifies. Its MRR (0.890) is within 0.02 of `hybrid`, but it is not better than `hybrid` on this set and misses one question `hybrid` finds. The table above is the final default configuration; the first row comes from an earlier run in which `hybrid` scored MRR 0.914 with 30 candidates.

## Answering

`POST /ask {"question": "..."}` retrieves with `hybrid_rerank`, asks the LLM for sentences that each carry quotes copied from the sources, and checks every quote against the text of the chunk it cites. A citation is valid only if its source id was provided and the normalised quote (case, whitespace, quote style, dashes and markdown emphasis ignored) is a substring of that chunk, or scores at least 90 on `rapidfuzz.partial_ratio` with three or more words. Sentences with no valid citation are dropped and reported in `dropped_sentences`; if nothing survives, the API abstains with `abstain_reason` set. `/ask` returns 503 until `ANTHROPIC_API_KEY` is set; `/search` works without it.

The check proves that each quote exists in the cited chunk. It does not prove that the sentence follows from the quote; that would need an entailment model, which is out of scope.

### Abstention threshold

If the best rerank score is below `MIN_RERANK_SCORE` the API abstains without calling the LLM. The default, -0.12, comes from the CI retrieval run: top `hybrid_rerank` scores of answerable questions ranged from -0.31 to 2.71 (median 1.78), and the 8 unanswerable ones scored -0.59, -0.48, -0.04, 0.14, 0.21, 0.83, 1.04 and 1.35. The highest threshold that keeps 95% of answerable questions (41 of 43) catches only 2 of 8 unanswerable ones, so the distributions overlap heavily and most abstentions rely on the LLM's `insufficient_evidence`. CI prints these numbers in the retrieval step summary; re-derive the threshold if the reranker or corpus changes.

### Answer eval

Not run in CI because it needs an API key and costs money:

```sh
docker compose run --rm -e ANTHROPIC_API_KEY api cited eval answer
```

It answers every golden question with the real LLM and writes `eval/results/answer.json`: answered rate on answerable questions, correct-abstention rate on unanswerable ones, citation validity (valid citations over all the LLM produced, before dropping), share of answers with a dropped sentence, source hit (a cited chunk comes from an expected file, over answered answerable questions) and p50/p95 latency.

## Security

`/search` and `/ask` require an `X-API-Key` header. `API_KEYS` is a JSON object mapping each key to the groups it may read, for example `{"k1": ["all"], "k2": ["finance"]}`. A chunk is returned only if one of the key's groups is in its `allowed_groups`, and the filter is applied inside every Qdrant query, so unreadable text never reaches the reranker or the LLM. Documents default to `["all"]`, and every authenticated key implicitly includes `all`, so `all` means any authenticated caller and restricted documents need their own group. A missing or unknown key gets 401. `/healthz`, `/readyz` and the static page are public.

Keys are held as SHA-256 digests and compared to every configured digest with `hmac.compare_digest`, so timing does not depend on which key matched. Keys are never logged; the access log carries the first 8 hex characters of the key's SHA-256 instead. Invalid `API_KEYS` JSON, or groups that are not non-empty lists of strings, stop the app at startup. With `API_KEYS` unset the app also refuses to start unless `ALLOW_ANONYMOUS=true`, which is for local development only (the caller reads group `all`); the dev compose file sets it and the production one must not.

Errors share one JSON shape, `{"error": ..., "detail": ..., "request_id": ...}`: 401 `unauthorized`, 422 `validation_error` (pydantic's detail list), 503 `index_unavailable` (Qdrant unreachable or collection missing), 503 `llm_unavailable` (Anthropic timeout, connection error, rate limit or 5xx after the SDK's retries; `Retry-After` is set on rate limits), 503 `busy`, and 500 `internal`. Tracebacks are logged, never returned. Every response carries `X-Request-ID`: a client-supplied value of up to 64 characters from `[A-Za-z0-9-]` is kept, anything else is replaced by a UUID. Each request writes one JSON access log line.

Inference is CPU-bound, so at most `MAX_CONCURRENT_REQUESTS` (default 4) searches run at once; a request that cannot get a slot within `QUEUE_TIMEOUT_S` (default 10) gets 503 `busy`. The LLM call is outside that limit. `ONNX_THREADS` caps the threads each model uses. Request bodies are bounded by validation (queries and questions are at most 1000 characters), but the server reads a body before validating it, so put a body size limit on the reverse proxy. `/docs`, `/redoc` and `/openapi.json` are off unless `EXPOSE_DOCS=true`.

The api runs one uvicorn worker because each worker process loads its own copy of every model; to scale, run more containers behind the proxy. In compose the api has a read-only root filesystem with a tmpfs `/tmp`, and api and qdrant have memory and CPU limits (2 GB / 2 CPUs and 512 MB / 1 CPU) that fit a 4 GB VM. Qdrant requires its own API key (`QDRANT_API_KEY`) and its port is published on localhost only.

Deliberately not included: per-key rate limiting (the concurrency cap protects the CPU, and abuse control belongs at the proxy), OAuth or JWT (static keys are enough for service-to-service use and keep the surface small), metrics and tracing (structured logs with request ids cover v1), and a database (keys come from the environment, so rotating one is a redeploy).
