FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.12-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

ENV MODEL_CACHE_DIR=/models
RUN /app/.venv/bin/python -c "from cited.config import Settings; \
from cited.retrieval.embed import FastEmbedDense, FastEmbedSparse; \
from cited.retrieval.rerank import FastEmbedReranker; \
s = Settings(); \
FastEmbedDense(s.dense_model, s.model_cache_dir); \
FastEmbedSparse(s.sparse_model, s.model_cache_dir); \
FastEmbedReranker(s.reranker_model, s.model_cache_dir)"

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /models /models
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MODEL_CACHE_DIR=/models HF_HUB_OFFLINE=1
USER app
WORKDIR /home/app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "cited.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
