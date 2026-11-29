"""Phase 12 Step C1: admin password (scrypt hash, limiter, require_admin) + GET /documents.

tmp_path stores, stub model, mocked Ollama; fake clocks only. The password is
a distinctive marker that must never appear in logs, bodies or headers.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import logging
import sys
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_pipeline import status_db
from rag_pipeline.api import admin
from rag_pipeline.api.admin import (
    INVALID_PASSWORD,
    NOT_CONFIGURED,
    TOO_MANY_ATTEMPTS,
    AttemptLimiter,
    PasswordHashFormatError,
    make_password_hash,
    parse_password_hash,
    verify_password,
)
from rag_pipeline.api.app import create_app
from rag_pipeline.config import PROJECT_ROOT, Settings
from rag_pipeline.status_db import StatusStore
from tests.test_api_app import ClientFactory, SpyLoader, ollama_ok, settings_for

PASSWORD = "Admin-Secret-QZ-7741"
WRONG = "Wrong-Secret-QZ-0000"
SECRETS = (PASSWORD, WRONG)
HASH = make_password_hash(PASSWORD)
T0 = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_app(
    tmp_path: Path, hash_value: str | None = HASH, clock: FakeClock | None = None
) -> tuple[Any, Settings]:
    settings = settings_for(tmp_path, admin_password_hash=hash_value)
    kwargs: dict[str, Any] = {} if clock is None else {"admin_clock": clock}
    app = create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=ClientFactory(ollama_ok()),
        configure_logging=False,
        **kwargs,
    )
    return app, settings


def get_docs(client: TestClient, password: str | None) -> httpx.Response:
    headers = {} if password is None else {"X-Admin-Password": password}
    return client.get("/documents", headers=headers)


def assert_no_secret(*texts: str) -> None:
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


def response_text(response: httpx.Response) -> str:
    return response.text + str(dict(response.headers))


# --- hash format ---------------------------------------------------------------------------


def test_hash_round_trip() -> None:
    value = make_password_hash(PASSWORD)
    parsed = parse_password_hash(value)

    assert value.startswith("scrypt$16384$8$1$")
    assert len(parsed.salt) == 16 and len(parsed.key) == 32
    assert parsed.encode() == value
    assert verify_password(PASSWORD.encode("utf-8"), parsed) is True
    assert verify_password(WRONG.encode("utf-8"), parsed) is False
    assert PASSWORD not in value


def test_each_hash_gets_a_fresh_salt() -> None:
    assert make_password_hash(PASSWORD) != make_password_hash(PASSWORD)


def test_non_ascii_password_round_trip_through_the_header_encoding() -> None:
    value = make_password_hash("pässwörd-λ-12345")

    # Starlette hands the header over latin-1 decoded; admin re-encodes to raw bytes.
    sent = "pässwörd-λ-12345".encode("utf-8").decode("latin-1")
    assert verify_password(sent.encode("latin-1"), parse_password_hash(value))


def _salt() -> str:
    return base64.b64encode(b"s" * 16).decode()


def _key(size: int = 32) -> str:
    return base64.b64encode(b"k" * size).decode()


@pytest.mark.parametrize(
    "value",
    [
        "",
        "plain-password-pasted-by-mistake",
        f"bcrypt$16384$8$1${_salt()}${_key()}",
        f"scrypt$1024$8$1${_salt()}${_key()}",
        f"scrypt$16384$8$2${_salt()}${_key()}",
        f"scrypt$16384$8$1${_salt()}",
        f"scrypt$16384$8$1${_salt()}${_key()}$extra",
        f"scrypt$16384$8$1$not*base64${_key()}",
        f"scrypt$16384$8$1${base64.b64encode(b's' * 8).decode()}${_key()}",
        f"scrypt$16384$8$1${_salt()}${_key(16)}",
    ],
    ids=["empty", "plain", "scheme", "n", "p", "5-fields", "7-fields", "base64", "salt-len",
         "key-len"],
)
def test_malformed_hashes_are_refused(value: str) -> None:
    with pytest.raises(PasswordHashFormatError) as caught:
        parse_password_hash(value)

    if value:
        assert value not in str(caught.value)


def test_malformed_setting_is_a_startup_error_without_the_value() -> None:
    pasted = "MyRealPassword-pasted-here"

    with pytest.raises(ValidationError, match="RAG_ADMIN_PASSWORD_HASH is malformed") as caught:
        Settings(_env_file=None, admin_password_hash=pasted)

    assert pasted not in str(caught.value)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_setting_means_not_configured(value: str | None) -> None:
    assert Settings(_env_file=None, admin_password_hash=value).admin_password_hash is None


def test_hash_survives_a_real_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"RAG_ADMIN_PASSWORD_HASH={HASH}\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.admin_password_hash == HASH  # no $-interpolation by dotenv
    assert HASH not in repr(settings)


# --- AttemptLimiter ------------------------------------------------------------------------


def test_limiter_locks_after_five_failures_in_the_window() -> None:
    clock = FakeClock()
    limiter = AttemptLimiter(clock=clock)

    starts = [limiter.record_failure() for _ in range(5)]

    assert starts == [False, False, False, False, True]
    assert limiter.is_locked()
    clock.now += 15 * 60 - 1
    assert limiter.is_locked()
    clock.now += 1
    assert not limiter.is_locked()
    assert limiter.failure_count() == 0


def test_limiter_forgets_failures_outside_the_window() -> None:
    clock = FakeClock()
    limiter = AttemptLimiter(clock=clock)
    for _ in range(4):
        limiter.record_failure()
    clock.now += 15 * 60

    assert limiter.record_failure() is False
    assert limiter.failure_count() == 1


# --- require_admin through GET /documents ----------------------------------------------------


def test_not_configured_is_503_even_with_a_header(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, hash_value=None)

    with TestClient(app) as client:
        responses = [get_docs(client, None), get_docs(client, PASSWORD)]

    assert [r.status_code for r in responses] == [503, 503]
    assert all(r.json() == {"detail": NOT_CONFIGURED} for r in responses)


def test_missing_and_wrong_password_give_the_same_401(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        missing, wrong, empty = (get_docs(client, p) for p in (None, WRONG, ""))

    assert missing.status_code == wrong.status_code == empty.status_code == 401
    assert missing.content == wrong.content == empty.content
    assert wrong.json() == {"detail": INVALID_PASSWORD}
    assert_no_secret(response_text(wrong))


def test_correct_password_lists_documents(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = get_docs(client, PASSWORD)

    assert response.status_code == 200
    assert response.json() == {"documents": []}
    assert_no_secret(response_text(response))


def test_lockout_after_five_wrong_passwords_runs_no_scrypt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    app, _ = make_app(tmp_path, clock=clock)
    derive_calls: list[int] = []
    real_derive = admin._derive

    def counting_derive(password: bytes, salt: bytes) -> bytes:
        derive_calls.append(1)
        return real_derive(password, salt)

    monkeypatch.setattr(admin, "_derive", counting_derive)

    with TestClient(app) as client:
        wrong = [get_docs(client, WRONG).status_code for _ in range(5)]
        calls_after_five = len(derive_calls)
        locked_wrong = get_docs(client, WRONG)
        locked_right = get_docs(client, PASSWORD)  # a correct password does not unlock
        locked_missing = get_docs(client, None)
        calls_while_locked = len(derive_calls) - calls_after_five
        clock.now += 15 * 60
        after_expiry = get_docs(client, PASSWORD)

    assert wrong == [401] * 5
    assert calls_after_five == 5
    for response in (locked_wrong, locked_right, locked_missing):
        assert response.status_code == 429
        assert response.json() == {"detail": TOO_MANY_ATTEMPTS}
    assert calls_while_locked == 0  # checked BEFORE scrypt
    assert after_expiry.status_code == 200


def test_missing_header_is_not_counted(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, clock=FakeClock())

    with TestClient(app) as client:
        missing = [get_docs(client, None).status_code for _ in range(10)]
        then = get_docs(client, PASSWORD).status_code

    assert missing == [401] * 10 and then == 200


def test_correct_password_clears_earlier_failures(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, clock=FakeClock())

    with TestClient(app) as client:
        first = [get_docs(client, WRONG).status_code for _ in range(4)]
        ok = get_docs(client, PASSWORD).status_code
        second = [get_docs(client, WRONG).status_code for _ in range(4)]
        still_ok = get_docs(client, PASSWORD).status_code

    assert first == second == [401] * 4
    assert ok == still_ok == 200


def test_overlong_header_is_wrong_without_scrypt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = make_app(tmp_path, clock=FakeClock())
    calls: list[int] = []
    monkeypatch.setattr(admin, "_derive", lambda *a: calls.append(1) or b"")

    with TestClient(app) as client:
        response = get_docs(client, "x" * 2000)

    assert response.status_code == 401 and calls == []


def test_compare_digest_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    real = admin.hmac.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        calls.append((len(a), len(b)))
        return real(a, b)

    monkeypatch.setattr(admin.hmac, "compare_digest", spy)
    app, _ = make_app(tmp_path, clock=FakeClock())

    with TestClient(app) as client:
        codes = [get_docs(client, p).status_code for p in (WRONG, PASSWORD)]

    assert codes == [401, 200]
    assert calls == [(32, 32), (32, 32)]


def test_nothing_secret_in_logs_or_bodies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app, _ = make_app(tmp_path, clock=FakeClock())

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            responses = [get_docs(client, WRONG) for _ in range(5)]
            responses += [get_docs(client, PASSWORD), get_docs(client, None)]

    assert [r.status_code for r in responses] == [401] * 5 + [429, 429]
    assert_no_secret(caplog.text, *(response_text(r) for r in responses))
    assert HASH not in caplog.text
    assert "Admin authentication failed on GET /documents" in caplog.text
    assert "admin access locked for 15 minutes" in caplog.text


def test_openapi_documents_the_header(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)
    spec = app.openapi()

    schemes = spec["components"]["securitySchemes"]
    assert any(s.get("name") == "X-Admin-Password" and s.get("in") == "header"
               for s in schemes.values())
    assert set(spec["paths"]["/documents"]["get"]["responses"]) >= {"200", "401", "429", "503"}


# --- GET /documents content ----------------------------------------------------------------


def test_documents_fields_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter(T0 + timedelta(minutes=m) for m in range(100))
    monkeypatch.setattr(status_db, "_utc_now", lambda: next(times))
    app, settings = make_app(tmp_path)

    with TestClient(app) as client:
        store: StatusStore = app.state.pipeline.ingest_context.store
        store.register_document("a" * 64, "first.pdf")
        store.register_document("b" * 64, "second.pdf")
        store.register_document("c" * 64, "third.pdf")
        store.mark_processing("a" * 64)  # first.pdf: newest change
        store.mark_failed("a" * 64, "PdfTooManyPagesError: 4 pages exceeds the limit of 3")
        body = get_docs(client, PASSWORD).json()

    docs = body["documents"]
    assert [d["filename"] for d in docs] == ["first.pdf", "third.pdf", "second.pdf"]
    assert set(docs[0]) == {
        "doc_id", "filename", "status", "attempts", "chunk_count", "error_message",
        "created_at", "updated_at",
    }
    assert docs[0]["status"] == "failed" and docs[0]["attempts"] == 1
    assert docs[0]["error_message"] == "PdfTooManyPagesError: 4 pages exceeds the limit of 3"
    assert docs[1]["status"] == "pending" and docs[1]["chunk_count"] is None
    updated = [d["updated_at"] for d in docs]
    assert updated == sorted(updated, reverse=True)
    assert str(settings.inbox_dir) not in str(body) and ":\\" not in str(body)


# --- scripts/make_admin_hash.py --------------------------------------------------------------


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "make_admin_hash.py"
    spec = importlib.util.spec_from_file_location("make_admin_hash", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("make_admin_hash", module)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def run_script(
    answers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, str, str]:
    monkeypatch.chdir(tmp_path)
    replies = iter(answers)

    def reader(prompt: str) -> str:
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = script.main(read_password=reader)
    return code, out.getvalue(), err.getvalue()


def test_script_prints_only_the_settings_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out, err = run_script([PASSWORD, PASSWORD], tmp_path, monkeypatch)

    assert code == 0 and err == ""
    lines = out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("RAG_ADMIN_PASSWORD_HASH=scrypt$16384$8$1$")
    parsed = parse_password_hash(lines[0].split("=", 1)[1])
    assert verify_password(PASSWORD.encode("utf-8"), parsed)
    assert PASSWORD not in out
    assert list(tmp_path.iterdir()) == []  # wrote no file


@pytest.mark.parametrize(
    ("answers", "reason"),
    [
        ([PASSWORD, WRONG], "do not match"),
        (["short-11chr", "short-11chr"], "at least 12 characters"),
        ([], "no password entered"),
    ],
    ids=["mismatch", "too-short", "no-input"],
)
def test_script_refuses_and_prints_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: list[str], reason: str
) -> None:
    code, out, err = run_script(answers, tmp_path, monkeypatch)

    assert code == 1 and out == ""
    assert reason in err
    assert_no_secret(err)
    assert list(tmp_path.iterdir()) == []


def test_script_accepts_exactly_12_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out, _ = run_script(["x" * 12, "x" * 12], tmp_path, monkeypatch)

    assert code == 0 and out.startswith("RAG_ADMIN_PASSWORD_HASH=")
