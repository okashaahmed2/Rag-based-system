"""Tests for rag_pipeline.config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_pipeline import config
from rag_pipeline.config import PROJECT_ROOT, Settings, get_settings


def test_project_root_is_derived_from_package_location() -> None:
    assert PROJECT_ROOT == Path(config.__file__).resolve().parents[2]
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_defaults_load_without_env_file() -> None:
    settings = Settings(_env_file=None)

    assert settings.project_root == PROJECT_ROOT
    assert settings.inbox_dir == PROJECT_ROOT / "data" / "inbox"
    assert settings.processed_dir == PROJECT_ROOT / "data" / "processed"
    assert settings.failed_dir == PROJECT_ROOT / "data" / "failed"
    assert settings.log_dir == PROJECT_ROOT / "logs"
    assert settings.log_level == "INFO"


def test_project_root_does_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    settings = Settings(_env_file=None)

    assert settings.project_root == PROJECT_ROOT
    assert settings.inbox_dir == PROJECT_ROOT / "data" / "inbox"


def test_env_var_overrides_default_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_LOG_LEVEL", "debug")

    settings = Settings(_env_file=None)

    assert settings.log_level == "DEBUG"


def test_env_var_overrides_default_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_INBOX_DIR", str(tmp_path / "my_inbox"))

    settings = Settings(_env_file=None)

    assert settings.inbox_dir == tmp_path / "my_inbox"


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_LOG_LEVEL=warning\nUNRELATED_VAR=x\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.log_level == "WARNING"


def test_env_var_takes_precedence_over_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_LOG_LEVEL=WARNING\n", encoding="utf-8")
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")

    settings = Settings(_env_file=env_file)

    assert settings.log_level == "ERROR"


def test_unknown_rag_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_NOT_A_SETTING", "whatever")

    settings = Settings(_env_file=None)

    assert not hasattr(settings, "not_a_setting")


@pytest.mark.parametrize("bad_level", ["verbose", "", "TRACE"])
def test_invalid_log_level_raises_validation_error(
    bad_level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LOG_LEVEL", bad_level)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_relative_paths_resolve_under_project_root(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        inbox_dir=Path("custom/inbox"),
        log_dir=Path("my_logs"),
    )

    assert settings.inbox_dir == tmp_path / "custom" / "inbox"
    assert settings.log_dir == tmp_path / "my_logs"
    assert settings.processed_dir == tmp_path / "data" / "processed"


def test_absolute_path_is_kept_as_given(tmp_path: Path) -> None:
    absolute = tmp_path / "elsewhere" / "failed"

    settings = Settings(_env_file=None, project_root=tmp_path / "root", failed_dir=absolute)

    assert settings.failed_dir == absolute


def test_settings_do_not_create_directories(tmp_path: Path) -> None:
    Settings(_env_file=None, project_root=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_chunk_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.chunk_size == 600
    assert settings.chunk_overlap == 120


def test_chunk_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHUNK_SIZE", "500")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "0")

    settings = Settings(_env_file=None)

    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 0


def test_chunk_size_minimum_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHUNK_SIZE", "100")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "99")

    settings = Settings(_env_file=None)

    assert (settings.chunk_size, settings.chunk_overlap) == (100, 99)


@pytest.mark.parametrize(
    ("size", "overlap", "message"),
    [
        ("99", "0", "RAG_CHUNK_SIZE must be >= 100"),
        ("0", "0", "RAG_CHUNK_SIZE must be >= 100"),
        ("-800", "0", "RAG_CHUNK_SIZE must be >= 100"),
        ("800", "-1", "RAG_CHUNK_OVERLAP must be >= 0"),
        ("800", "800", "RAG_CHUNK_OVERLAP must be >= 0"),
        ("800", "900", "RAG_CHUNK_OVERLAP must be >= 0"),
    ],
)
def test_invalid_chunk_settings_raise_clear_error(
    size: str, overlap: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CHUNK_SIZE", size)
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", overlap)

    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)


@pytest.mark.parametrize("bad_value", ["eight hundred", "8.5", ""])
def test_non_integer_chunk_size_raises(
    bad_value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CHUNK_SIZE", bad_value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_chroma_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.chroma_path == PROJECT_ROOT / "data" / "chroma"
    assert settings.chroma_collection_name == "chunks"


def test_chroma_settings_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("RAG_CHROMA_COLLECTION_NAME", "  my_chunks  ")

    settings = Settings(_env_file=None)

    assert settings.chroma_path == tmp_path / "store"
    assert settings.chroma_collection_name == "my_chunks"


def test_relative_chroma_path_resolves_under_project_root(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=tmp_path, chroma_path=Path("vs"))

    assert settings.chroma_path == tmp_path / "vs"


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_empty_chroma_collection_name_raises(
    bad_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CHROMA_COLLECTION_NAME", bad_name)

    with pytest.raises(ValidationError, match="RAG_CHROMA_COLLECTION_NAME must not be empty"):
        Settings(_env_file=None)


def test_status_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.status_db_path == PROJECT_ROOT / "data" / "status.db"
    assert settings.max_ingest_attempts == 3


def test_status_settings_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_STATUS_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("RAG_MAX_INGEST_ATTEMPTS", "1")

    settings = Settings(_env_file=None)

    assert settings.status_db_path == tmp_path / "s.db"
    assert settings.max_ingest_attempts == 1


def test_relative_status_db_path_resolves_under_project_root(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, project_root=tmp_path, status_db_path=Path("db/x.db")
    )

    assert settings.status_db_path == tmp_path / "db" / "x.db"


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_invalid_max_ingest_attempts_raises(
    bad_value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_MAX_INGEST_ATTEMPTS", bad_value)

    with pytest.raises(ValidationError, match="RAG_MAX_INGEST_ATTEMPTS must be >= 1"):
        Settings(_env_file=None)


def test_needs_ocr_dir_default_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert Settings(_env_file=None).needs_ocr_dir == PROJECT_ROOT / "data" / "needs_ocr"

    monkeypatch.setenv("RAG_NEEDS_OCR_DIR", str(tmp_path / "ocr"))

    assert Settings(_env_file=None).needs_ocr_dir == tmp_path / "ocr"


def test_relative_needs_ocr_dir_resolves_under_project_root(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=tmp_path, needs_ocr_dir=Path("ocr"))

    assert settings.needs_ocr_dir == tmp_path / "ocr"


def test_bind_address_is_not_a_setting() -> None:
    assert not {"api_host", "api_port"} & set(Settings.model_fields)


def test_old_api_host_and_port_in_env_file_are_ignored(tmp_path: Path) -> None:
    """An old .env with RAG_API_HOST / RAG_API_PORT (even invalid) must not break startup."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "RAG_API_HOST=0.0.0.0\nRAG_API_PORT=not-a-port\nRAG_QUERY_TOP_K=7\n", encoding="utf-8"
    )

    settings = Settings(_env_file=env_file)

    assert Settings.model_config["extra"] == "ignore"
    assert settings.query_top_k == 7  # the file was read
    assert not hasattr(settings, "api_host") and not hasattr(settings, "api_port")


def test_old_api_host_and_port_in_environment_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_API_HOST", "0.0.0.0")
    monkeypatch.setenv("RAG_API_PORT", "-1")

    settings = Settings(_env_file=None)

    assert not hasattr(settings, "api_host") and not hasattr(settings, "api_port")


def test_api_hardening_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.api_max_body_bytes == 65536
    assert settings.api_docs_enabled is False
    assert settings.api_allowed_hosts == ["127.0.0.1", "localhost"]


def test_api_hardening_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_MAX_BODY_BYTES", "1024")
    monkeypatch.setenv("RAG_API_DOCS_ENABLED", "true")
    monkeypatch.setenv("RAG_API_ALLOWED_HOSTS", '[" 127.0.0.1 ", "rag.local"]')

    settings = Settings(_env_file=None)

    assert settings.api_max_body_bytes == 1024
    assert settings.api_docs_enabled is True
    assert settings.api_allowed_hosts == ["127.0.0.1", "rag.local"]


@pytest.mark.parametrize("bad_size", ["1023", "0", "-1"])
def test_too_small_api_max_body_bytes_raises(
    bad_size: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_API_MAX_BODY_BYTES", bad_size)

    with pytest.raises(ValidationError, match="RAG_API_MAX_BODY_BYTES must be >= 1024"):
        Settings(_env_file=None)


@pytest.mark.parametrize("bad_hosts", ["[]", '[""]', '["127.0.0.1", "  "]'])
def test_empty_api_allowed_hosts_raise(bad_hosts: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_ALLOWED_HOSTS", bad_hosts)

    with pytest.raises(ValidationError, match="RAG_API_ALLOWED_HOSTS must be a non-empty list"):
        Settings(_env_file=None)


def test_wildcard_api_allowed_host_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_ALLOWED_HOSTS", '["*"]')

    with pytest.raises(ValidationError, match=r"must not contain '\*'"):
        Settings(_env_file=None)


def test_get_settings_is_cached() -> None:
    first = get_settings()

    assert get_settings() is first

    get_settings.cache_clear()
    assert get_settings() is not first
