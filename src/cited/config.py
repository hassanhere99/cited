from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: SecretStr | None = None
    collection: str = "chunks"

    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "jinaai/jina-reranker-v1-tiny-en"
    model_cache_dir: str | None = None
    embed_batch_size: int = 64
    onnx_threads: int | None = Field(default=None, ge=1)

    url_base: str = ""
    chunk_max_words: int = 350
    chunk_target_words: int = 250
    chunk_min_words: int = 20

    candidate_k: int = 20
    top_k: int = 6

    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 2048
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    min_rerank_score: float = -0.12

    api_keys: SecretStr | None = None
    allow_anonymous: bool = False
    expose_docs: bool = False
    max_concurrent_requests: int = Field(default=4, ge=1)
    queue_timeout_s: float = Field(default=10.0, gt=0)
