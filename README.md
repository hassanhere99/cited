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

## Retrieval eval

`cited eval retrieval` scores each search mode on a golden set of 51 questions (43 answerable, 8 that the corpus does not answer) written against the 400-odd documents of the vendored PostHog handbook. Answerable questions are paraphrased rather than quoted, and each lists every file that answers it. Metrics are computed over the answerable questions, counting distinct source files rather than chunks. CI runs it against real models and fails if `hybrid_rerank` hit@6 or MRR drops more than 0.03 below `eval/baseline.json`.

| mode | hit@1 | hit@3 | hit@6 | MRR | p50 latency (ms) |
|---|---|---|---|---|---|
| dense | 0.791 | 0.907 | 0.953 | 0.857 | 15 |
| bm25 | 0.698 | 0.884 | 0.907 | 0.795 | 3 |
| hybrid | 0.860 | 0.953 | 1.000 | 0.914 | 15 |
| hybrid_rerank | 0.860 | 0.953 | 0.953 | 0.907 | 18618 |

- `dense`: cosine similarity on `bge-small-en-v1.5` embeddings.
- `bm25`: sparse BM25 scoring inside Qdrant.
- `hybrid`: dense and BM25 candidates fused with reciprocal rank fusion.
- `hybrid_rerank`: the top 30 hybrid candidates re-scored by the `bge-reranker-base` cross-encoder.

Latencies are from a GitHub-hosted CPU runner; the reranker dominates.

The two answerable questions that `hybrid_rerank` misses are both found by plain `hybrid`: the cross-encoder pushes the right document out of the top 6. `hybrid` hit@1 varied between 0.814 and 0.860 across two CI runs on identical code and index, so differences of one question are noise at this set size.
