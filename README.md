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
