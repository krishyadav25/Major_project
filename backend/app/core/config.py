"""Centralized application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory (D:\Major_Project)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Application metadata
    app_name: str = Field(default="adapted-reasoning-rag", alias="APP_NAME")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=False, alias="DEBUG")

    # Server & security configuration
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT", ge=1, le=65535)
    cors_allowed_origins: list[str] | str = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        alias="CORS_ALLOWED_ORIGINS",
    )

    # Logging configuration
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # API routing & request safeguards
    api_v1_prefix: str = Field(default="/api/v1", alias="API_V1_PREFIX")
    max_question_length: int = Field(default=1000, alias="MAX_QUESTION_LENGTH", ge=32, le=8000)
    session_ttl_seconds: int = Field(default=1800, alias="SESSION_TTL_SECONDS", ge=60, le=86400)
    max_concurrent_inferences: int = Field(
        default=1,
        alias="MAX_CONCURRENT_INFERENCES",
        ge=1,
        le=8,
    )
    inference_queue_timeout_seconds: float = Field(
        default=15.0,
        alias="INFERENCE_QUEUE_TIMEOUT_SECONDS",
        gt=0.0,
    )

    # Ollama LLM configuration (local development default: Qwen2.5-3B)
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    reasoning_model: str = Field(default="qwen2.5:3b-instruct", alias="REASONING_MODEL")
    generation_model: str = Field(default="qwen2.5:3b-instruct", alias="GENERATION_MODEL")
    decomposition_prompt_version: str = Field(default="v3", alias="DECOMPOSITION_PROMPT_VERSION")
    verification_prompt_version: str = Field(default="v1", alias="VERIFICATION_PROMPT_VERSION")
    generation_prompt_version: str = Field(default="v1", alias="GENERATION_PROMPT_VERSION")
    ollama_num_ctx: int = Field(default=2048, alias="OLLAMA_NUM_CTX", ge=512, le=32768)
    ollama_num_predict: int = Field(default=512, alias="OLLAMA_NUM_PREDICT", ge=64, le=4096)
    ollama_timeout_seconds: float = Field(default=120.0, alias="OLLAMA_TIMEOUT_SECONDS", gt=0.0)

    # Retrieval & evidence sufficiency configuration
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")
    retrieval_top_k: int = Field(default=2, alias="RETRIEVAL_TOP_K", ge=1, le=20)
    evidence_confidence_threshold: float = Field(
        default=0.6,
        alias="EVIDENCE_CONFIDENCE_THRESHOLD",
        ge=0.0,
        le=1.0,
    )

    # Persistent knowledge-base paths
    chroma_persist_dir: str = Field(
        default=str(ROOT_DIR / "data" / "processed" / "chroma_db"),
        alias="CHROMA_PERSIST_DIR",
    )
    chroma_collection_name: str = Field(
        default="official_schemes",
        alias="CHROMA_COLLECTION_NAME",
    )
    bm25_index_path: str = Field(
        default=str(ROOT_DIR / "data" / "processed" / "bm25_index.json"),
        alias="BM25_INDEX_PATH",
    )
    corpus_manifest_path: str = Field(
        default=str(ROOT_DIR / "data" / "corpus_manifest.json"),
        alias="CORPUS_MANIFEST_PATH",
    )
    eager_load_kb: bool = Field(default=False, alias="EAGER_LOAD_KB")

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]

    @property
    def cors_origins_list(self) -> list[str]:
        """Normalized list of allowed CORS origin strings."""
        return (
            list(self.cors_allowed_origins)
            if isinstance(self.cors_allowed_origins, list)
            else self._parse_cors_origins(self.cors_allowed_origins)
        )


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()


# Default settings instance for easy importing
settings = get_settings()
