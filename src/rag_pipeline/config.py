"""Application configuration loaded from environment variables and ``.env``.

Settings are read from ``RAG_``-prefixed environment variables and from an
optional ``.env`` file in the project root. Environment variables take
precedence over ``.env`` values, which take precedence over the defaults.

Importing this module has no side effects: no directories are created and no
files are read. The ``.env`` file is only read when :class:`Settings` is
instantiated (for example through :func:`get_settings`).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/rag_pipeline/config.py -> parents[0]=rag_pipeline, [1]=src, [2]=project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_PATH_FIELDS: tuple[str, ...] = (
    "inbox_dir",
    "processed_dir",
    "failed_dir",
    "needs_ocr_dir",
    "log_dir",
    "chroma_path",
    "status_db_path",
    "web_dir",
)

#: Smallest allowed ``chunk_size`` setting, in characters.
MIN_CHUNK_SIZE = 100

#: Smallest allowed ``llm_num_ctx`` setting, in tokens.
MIN_LLM_NUM_CTX = 512
#: Largest allowed ``llm_temperature`` setting.
MAX_LLM_TEMPERATURE = 2.0
#: Allowed range of the ``llm_max_answer_tokens`` setting.
MIN_LLM_MAX_ANSWER_TOKENS = 16
MAX_LLM_MAX_ANSWER_TOKENS = 2048
#: Allowed range of the ``query_top_k`` setting.
MIN_QUERY_TOP_K = 1
MAX_QUERY_TOP_K = 20
#: Smallest allowed ``api_max_body_bytes`` setting.
MIN_API_MAX_BODY_BYTES = 1024
#: Smallest allowed ``job_retention_days`` setting.
MIN_JOB_RETENTION_DAYS = 1
#: One allowed CORS origin: https, lower-case host, nothing after it.
CORS_ORIGIN_PATTERN = re.compile(r"^https://[a-z0-9.-]+$")
#: Smallest allowed ``max_pdf_bytes`` / ``max_pdf_pages`` settings.
MIN_MAX_PDF_BYTES = 1024
MIN_MAX_PDF_PAGES = 1


class Settings(BaseSettings):
    """Typed application settings.

    Relative directory paths are resolved against ``project_root``; absolute
    paths are kept exactly as given.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Never echo a raw value in a startup error (someone may paste the admin
        # password into RAG_ADMIN_PASSWORD_HASH by mistake).
        hide_input_in_errors=True,
    )

    project_root: Path = PROJECT_ROOT
    inbox_dir: Path = Path("data/inbox")
    processed_dir: Path = Path("data/processed")
    failed_dir: Path = Path("data/failed")
    #: PDFs without extractable text, waiting for OCR (Phase 13).
    needs_ocr_dir: Path = Path("data/needs_ocr")
    log_dir: Path = Path("logs")
    log_level: LogLevel = "INFO"
    #: Maximum chunk length in characters (not tokens).
    chunk_size: int = 600
    #: Maximum overlap between consecutive chunks of a page, in characters.
    chunk_overlap: int = 120
    #: Sentence Transformers model used for both ingestion and query.
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    #: Number of chunks encoded per batch.
    embedding_batch_size: int = 32
    #: True = load the model from the local Hugging Face cache only (no Hub calls).
    embedding_local_files_only: bool = False
    #: Folder of the persistent ChromaDB vector store.
    chroma_path: Path = Path("data/chroma")
    #: Name of the ChromaDB collection holding the document chunks.
    chroma_collection_name: str = "chunks"
    #: SQLite file holding the document status register.
    status_db_path: Path = Path("data/status.db")
    #: Failed documents are retried until they have this many attempts.
    max_ingest_attempts: int = 3
    #: Largest PDF ingested, in bytes (50 MiB); larger -> failed, file not read.
    max_pdf_bytes: int = 52_428_800
    #: Most pages a PDF may have; more -> failed, no page text extracted.
    max_pdf_pages: int = 500
    #: Finished jobs are deleted this many days after they finished.
    job_retention_days: int = 7
    #: Base URL of the local Ollama server (stored without a trailing slash).
    #: 127.0.0.1, not localhost: on Windows localhost resolves to ::1 first while
    #: Ollama listens on IPv4 only, measured at ~2.2 s extra per new connection.
    ollama_base_url: str = "http://127.0.0.1:11434"
    #: Ollama model used to generate answers. granite4.2:3b was rejected: its template
    #: enables thinking, think:false leaks reasoning, and answers took 60-150 s on CPU.
    llm_model: str = "llama3.2:3b"
    #: Sampling temperature (0 = deterministic).
    llm_temperature: float = 0.0
    #: Context window requested from Ollama, in tokens (prompt + answer).
    llm_num_ctx: int = 4096
    #: Timeout of one HTTP request to Ollama, in seconds.
    llm_timeout_seconds: float = 120.0
    #: Most tokens the LLM may generate per answer (Ollama ``num_predict``).
    llm_max_answer_tokens: int = 256
    #: Most tokens the LLM may generate per structured extraction (Ollama ``num_predict``);
    #: about 70 tokens per glossary item were measured, so 768 leaves room for ~10 items.
    llm_max_extraction_tokens: int = 768
    #: Number of chunks retrieved and sent to the LLM per question.
    query_top_k: int = 5
    # The API's bind address is NOT a setting: it comes only from uvicorn --host /
    # --port (keep 127.0.0.1). Unknown RAG_* keys such as an old RAG_API_HOST in
    # .env are ignored (extra="ignore").
    #: Largest accepted HTTP request body, in bytes (larger -> HTTP 413).
    api_max_body_bytes: int = 65536
    #: True = serve /docs, /redoc and /openapi.json; False = those paths are 404.
    api_docs_enabled: bool = False
    #: Accepted ``Host`` header values (anything else -> HTTP 400). n8n calls 127.0.0.1.
    api_allowed_hosts: list[str] = ["127.0.0.1", "localhost"]
    #: scrypt hash of the shared admin password (scripts/make_admin_hash.py);
    #: None/empty = admin endpoints answer 503. Never the password itself.
    admin_password_hash: str | None = Field(default=None, repr=False)
    #: Folder of the static web UI (index.html, ...), served at /ui; it must exist.
    web_dir: Path = Path("web")
    #: Exact browser origins allowed by CORS (e.g. a Vercel page); empty = no CORS.
    api_cors_origins: list[str] = []
    #: Most /query requests answered at the same time (all callers); more -> 429.
    query_max_concurrent: int = 2
    #: Most /query requests per minute from REMOTE callers (tunnel), all together.
    public_query_per_minute: int = 20

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: object) -> object:
        """Accept log levels case-insensitively and store them upper-case."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("embedding_batch_size")
    @classmethod
    def _check_embedding_batch_size(cls, value: int) -> int:
        """Require ``embedding_batch_size >= 1``."""
        if value < 1:
            raise ValueError(f"RAG_EMBEDDING_BATCH_SIZE must be >= 1, got {value}")
        return value

    @field_validator("chroma_collection_name")
    @classmethod
    def _check_chroma_collection_name(cls, value: str) -> str:
        """Require a non-empty collection name (surrounding whitespace removed)."""
        name = value.strip()
        if not name:
            raise ValueError("RAG_CHROMA_COLLECTION_NAME must not be empty")
        return name

    @field_validator("max_ingest_attempts")
    @classmethod
    def _check_max_ingest_attempts(cls, value: int) -> int:
        """Require ``max_ingest_attempts >= 1``."""
        if value < 1:
            raise ValueError(f"RAG_MAX_INGEST_ATTEMPTS must be >= 1, got {value}")
        return value

    @field_validator("max_pdf_bytes")
    @classmethod
    def _check_max_pdf_bytes(cls, value: int) -> int:
        """Require ``max_pdf_bytes >= MIN_MAX_PDF_BYTES``."""
        if value < MIN_MAX_PDF_BYTES:
            raise ValueError(f"RAG_MAX_PDF_BYTES must be >= {MIN_MAX_PDF_BYTES}, got {value}")
        return value

    @field_validator("max_pdf_pages")
    @classmethod
    def _check_max_pdf_pages(cls, value: int) -> int:
        """Require ``max_pdf_pages >= MIN_MAX_PDF_PAGES``."""
        if value < MIN_MAX_PDF_PAGES:
            raise ValueError(f"RAG_MAX_PDF_PAGES must be >= {MIN_MAX_PDF_PAGES}, got {value}")
        return value

    @field_validator("admin_password_hash")
    @classmethod
    def _check_admin_password_hash(cls, value: str | None) -> str | None:
        """Empty -> None (unset); otherwise the scrypt format must parse (value never echoed)."""
        if value is None or not value.strip():
            return None
        from rag_pipeline.api.admin import PasswordHashFormatError, parse_password_hash

        try:
            parse_password_hash(value)
        except PasswordHashFormatError as exc:
            raise ValueError(f"RAG_ADMIN_PASSWORD_HASH is malformed: {exc}") from None
        return value.strip()

    @field_validator("job_retention_days")
    @classmethod
    def _check_job_retention_days(cls, value: int) -> int:
        """Require ``job_retention_days >= MIN_JOB_RETENTION_DAYS``."""
        if value < MIN_JOB_RETENTION_DAYS:
            raise ValueError(
                f"RAG_JOB_RETENTION_DAYS must be >= {MIN_JOB_RETENTION_DAYS}, got {value}"
            )
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def _check_ollama_base_url(cls, value: str) -> str:
        """Require an ``http(s)://`` URL; strip whitespace and trailing slashes."""
        url = value.strip().rstrip("/")
        scheme, separator, host = url.partition("://")
        if not separator or scheme.lower() not in ("http", "https") or not host:
            raise ValueError(
                f"RAG_OLLAMA_BASE_URL must be an http:// or https:// URL, got {value!r}"
            )
        return url

    @field_validator("llm_model")
    @classmethod
    def _check_llm_model(cls, value: str) -> str:
        """Require a non-empty model name (surrounding whitespace removed)."""
        name = value.strip()
        if not name:
            raise ValueError("RAG_LLM_MODEL must not be empty")
        return name

    @field_validator("llm_temperature")
    @classmethod
    def _check_llm_temperature(cls, value: float) -> float:
        """Require ``0 <= llm_temperature <= MAX_LLM_TEMPERATURE`` (NaN rejected)."""
        if not 0.0 <= value <= MAX_LLM_TEMPERATURE:
            raise ValueError(
                f"RAG_LLM_TEMPERATURE must be between 0 and {MAX_LLM_TEMPERATURE}, "
                f"got {value}"
            )
        return value

    @field_validator("llm_num_ctx")
    @classmethod
    def _check_llm_num_ctx(cls, value: int) -> int:
        """Require ``llm_num_ctx >= MIN_LLM_NUM_CTX``."""
        if value < MIN_LLM_NUM_CTX:
            raise ValueError(f"RAG_LLM_NUM_CTX must be >= {MIN_LLM_NUM_CTX}, got {value}")
        return value

    @field_validator("llm_timeout_seconds")
    @classmethod
    def _check_llm_timeout_seconds(cls, value: float) -> float:
        """Require ``llm_timeout_seconds > 0`` (NaN rejected)."""
        if not value > 0:
            raise ValueError(f"RAG_LLM_TIMEOUT_SECONDS must be > 0, got {value}")
        return value

    @field_validator("llm_max_answer_tokens")
    @classmethod
    def _check_llm_max_answer_tokens(cls, value: int) -> int:
        """Require ``MIN_LLM_MAX_ANSWER_TOKENS <= value <= MAX_LLM_MAX_ANSWER_TOKENS``."""
        if not MIN_LLM_MAX_ANSWER_TOKENS <= value <= MAX_LLM_MAX_ANSWER_TOKENS:
            raise ValueError(
                f"RAG_LLM_MAX_ANSWER_TOKENS must be between {MIN_LLM_MAX_ANSWER_TOKENS} "
                f"and {MAX_LLM_MAX_ANSWER_TOKENS}, got {value}"
            )
        return value

    @field_validator("llm_max_extraction_tokens")
    @classmethod
    def _check_llm_max_extraction_tokens(cls, value: int) -> int:
        """Require ``MIN_LLM_MAX_ANSWER_TOKENS <= value <= MAX_LLM_MAX_ANSWER_TOKENS``."""
        if not MIN_LLM_MAX_ANSWER_TOKENS <= value <= MAX_LLM_MAX_ANSWER_TOKENS:
            raise ValueError(
                f"RAG_LLM_MAX_EXTRACTION_TOKENS must be between {MIN_LLM_MAX_ANSWER_TOKENS} "
                f"and {MAX_LLM_MAX_ANSWER_TOKENS}, got {value}"
            )
        return value

    @field_validator("query_top_k")
    @classmethod
    def _check_query_top_k(cls, value: int) -> int:
        """Require ``MIN_QUERY_TOP_K <= query_top_k <= MAX_QUERY_TOP_K``."""
        if not MIN_QUERY_TOP_K <= value <= MAX_QUERY_TOP_K:
            raise ValueError(
                f"RAG_QUERY_TOP_K must be between {MIN_QUERY_TOP_K} and "
                f"{MAX_QUERY_TOP_K}, got {value}"
            )
        return value

    @field_validator("api_max_body_bytes")
    @classmethod
    def _check_api_max_body_bytes(cls, value: int) -> int:
        """Require ``api_max_body_bytes >= MIN_API_MAX_BODY_BYTES``."""
        if value < MIN_API_MAX_BODY_BYTES:
            raise ValueError(
                f"RAG_API_MAX_BODY_BYTES must be >= {MIN_API_MAX_BODY_BYTES}, got {value}"
            )
        return value

    @field_validator("api_allowed_hosts")
    @classmethod
    def _check_api_allowed_hosts(cls, value: list[str]) -> list[str]:
        """Require at least one non-empty host; a bare ``*`` (any host) is refused."""
        hosts = [host.strip() for host in value]
        if not hosts or any(not host for host in hosts):
            raise ValueError("RAG_API_ALLOWED_HOSTS must be a non-empty list of non-empty hosts")
        if "*" in hosts:
            raise ValueError("RAG_API_ALLOWED_HOSTS must not contain '*' (it allows any host)")
        return hosts

    @field_validator("api_cors_origins")
    @classmethod
    def _check_api_cors_origins(cls, value: list[str]) -> list[str]:
        """Every origin is exactly ``https://<host>`` (lower case, no path, port or ``*``)."""
        for origin in value:
            if not isinstance(origin, str) or CORS_ORIGIN_PATTERN.fullmatch(origin) is None:
                raise ValueError(
                    "RAG_API_CORS_ORIGINS entries must look like https://example.vercel.app "
                    "(https, lower case, no path, no port, no '*')"
                )
        return list(value)

    @field_validator("query_max_concurrent", "public_query_per_minute")
    @classmethod
    def _check_query_limits(cls, value: int, info: ValidationInfo) -> int:
        """Require ``>= 1`` for both /query limits."""
        if value < 1:
            raise ValueError(f"RAG_{info.field_name.upper()} must be >= 1, got {value}")
        return value

    @model_validator(mode="after")
    def _check_chunk_sizes(self) -> Settings:
        """Require ``chunk_size >= MIN_CHUNK_SIZE`` and ``0 <= overlap < size``."""
        if self.chunk_size < MIN_CHUNK_SIZE:
            raise ValueError(
                f"RAG_CHUNK_SIZE must be >= {MIN_CHUNK_SIZE} characters, "
                f"got {self.chunk_size}"
            )
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "RAG_CHUNK_OVERLAP must be >= 0 and smaller than RAG_CHUNK_SIZE "
                f"({self.chunk_size}), got {self.chunk_overlap}"
            )
        return self

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> Settings:
        """Resolve relative directory paths against ``project_root``."""
        for name in _PATH_FIELDS:
            path: Path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, self.project_root / path)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (created once, then cached).

    Call ``get_settings.cache_clear()`` to force a reload, e.g. in tests.
    """
    return Settings()
