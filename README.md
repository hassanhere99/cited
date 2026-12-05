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
