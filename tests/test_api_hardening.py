"""Phase 12 Step A: error-response hardening, request limits and exposure controls.

Through the real app (tmp_path stores, stub model, mocked Ollama). Rule under
test: response bodies never contain an absolute path, an OS/httpx error text,
a URL, a traceback or a submitted value; logs may keep the details.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient

from rag_pipeline import llm as llm_module
from rag_pipeline.api import app as api_app
from rag_pipeline.api.app import (
    HEALTH_CHECK_TIMEOUT_SECONDS,
    INTERNAL_ERROR,
    create_app,
    ollama_health,
)
from rag_pipeline.api.jobs import job_error_message
from rag_pipeline.api.limits import BODY_TOO_LARGE, INVALID_CONTENT_LENGTH
from rag_pipeline.config import Settings
from rag_pipeline.status_db import StatusStore, StatusStoreError
from tests.test_api_app import LLM_MODEL, ClientFactory, SpyLoader, ollama_ok, settings_for
from tests.test_api_jobs import FakeRunner
from tests.test_api_query import SECRET_QUESTION, chat_body, ingest

#: Distinctive values that must never come back in a response body.
MARKER = "MARKER-QX-5521"
WIN_PATH = "C:\\Users\\someone\\secret-folder\\file.pdf"
DEFAULT_HOSTS: list[str] = list(Settings.model_fields["api_allowed_hosts"].default)


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_app(
    tmp_path: Path,
    handler: Any = None,
    *,
    factory: Any = None,
    runner: Any = None,
    **overrides: Any,
) -> tuple[Any, Settings]:
    values: dict[str, Any] = {
        "inbox_dir": tmp_path / "in",
        "processed_dir": tmp_path / "out" / "processed",
        "failed_dir": tmp_path / "out" / "failed",
        "needs_ocr_dir": tmp_path / "out" / "needs_ocr",
    }
    values.update(overrides)
    settings = settings_for(tmp_path, **values)
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {} if runner is None else {"inbox_runner": runner}
    app = create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=factory or ClientFactory(handler or ollama_ok()),
        configure_logging=False,
        **kwargs,
    )
    return app, settings


def assert_clean(text: str, *values: str) -> None:
    """No path, URL, traceback or given value in a response body."""
    for value in (WIN_PATH, "C:\\", "http://", "https://", "Traceback", *values):
        assert value not in text, value


# --- raw ASGI (to see whether the body was read) ---------------------------------------


class RawClient:
    def __init__(self, body: bytes = b"") -> None:
        self.body = body
        self.receive_calls = 0
        self.sent: list[dict[str, Any]] = []

    async def receive(self) -> dict[str, Any]:
        self.receive_calls += 1
        return {"type": "http.request", "body": self.body, "more_body": False}

    async def send(self, message: dict[str, Any]) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int:
        return int(next(m for m in self.sent if m["type"] == "http.response.start")["status"])

    @property
    def text(self) -> str:
        parts = [m.get("body", b"") for m in self.sent if m["type"] == "http.response.body"]
        return b"".join(parts).decode()


def raw_request(
    app: Any, host: str, headers: list[tuple[bytes, bytes]], body: bytes = b""
) -> RawClient:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/query",
        "raw_path": b"/query",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", host.encode()), (b"content-type", b"application/json"), *headers],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    client = RawClient(body)
    asyncio.run(app(scope, client.receive, client.send))
    return client


# --- Task 1.1: unhandled exceptions -> fixed 500 JSON -----------------------------------


def test_unhandled_error_is_a_fixed_500_and_logged_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"cannot open {WIN_PATH} at http://127.0.0.1:11434")

    app, _ = make_app(tmp_path)
    monkeypatch.setattr(api_app, "answer_question", broken)

    with caplog.at_level(logging.INFO):
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/query", json={"question": SECRET_QUESTION})

    assert response.status_code == 500
    assert response.json() == {"detail": INTERNAL_ERROR}
    assert response.headers["content-type"].startswith("application/json")
    assert_clean(response.text, SECRET_QUESTION, "RuntimeError")
    logged = [r for r in caplog.records if r.exc_info and r.name == "rag_pipeline.api.app"]
    assert len(logged) == 1 and logged[0].levelno == logging.ERROR
    assert "Unhandled RuntimeError on POST /query" in logged[0].getMessage()
    assert WIN_PATH in caplog.text  # full detail stays in the log
    assert SECRET_QUESTION not in caplog.text


def test_unhandled_error_still_raises_in_the_test_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bug")

    app, _ = make_app(tmp_path)
    monkeypatch.setattr(api_app, "answer_question", broken)

    with TestClient(app) as client:
        with pytest.raises(RuntimeError, match="bug"):
            client.post("/query", json={"question": "q?"})


def test_health_store_failure_is_a_fixed_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(self: StatusStore, status: Any = None) -> Any:
        raise StatusStoreError(f"Status database error in {WIN_PATH}: database is locked")

    app, _ = make_app(tmp_path)

    with TestClient(app, raise_server_exceptions=False) as client:
        monkeypatch.setattr(StatusStore, "list_documents", locked)
        response = client.get("/health")

    assert response.status_code == 500
    assert response.json() == {"detail": INTERNAL_ERROR}
    assert_clean(response.text, "database is locked")


def test_http_exceptions_keep_their_default_shape(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.get(f"/status/{'0' * 32}")

    assert response.status_code == 404
    assert response.json() == {"detail": "job not found"}


# --- Task 1.2: one 422 shape, never the submitted value ---------------------------------


@pytest.mark.parametrize(
    ("payload", "forbidden"),
    [
        ({"question": MARKER + "x" * 1000}, MARKER),
        ({"question": "ok?", "top_k": 99}, "99"),
        ({"question": "ok?", "top_k": MARKER}, MARKER),
        ({"question": {"nested": MARKER}}, MARKER),
        ({"top_k": 3, "extra": MARKER}, MARKER),
    ],
    ids=["long-question", "top_k-99", "top_k-str", "question-object", "missing-question"],
)
def test_query_422_has_one_shape_and_no_input(
    tmp_path: Path, payload: dict[str, Any], forbidden: str
) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.post("/query", json=payload)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    for item in detail:
        assert set(item) == {"loc", "msg", "type"}
        assert item["loc"][0] == "body"
    assert forbidden not in response.text
    for key in ('"input"', '"ctx"', '"url"'):
        assert key not in response.text
    assert_clean(response.text)


def test_malformed_json_422_has_the_same_shape(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.post(
            "/query",
            content=b'{"question": "' + MARKER.encode() + b'"',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    (item,) = response.json()["detail"]
    assert set(item) == {"loc", "msg", "type"} and item["type"] == "json_invalid"
    assert MARKER not in response.text


@pytest.mark.parametrize(
    ("filename", "error_type"),
    [
        (f"{MARKER}/../a.pdf", "value_error"),
        (f"C:\\{MARKER}.pdf", "value_error"),
        (f"{MARKER}.txt", "value_error"),
        (MARKER + "x" * 300 + ".pdf", "string_too_long"),
    ],
    ids=["dotdot", "absolute", "txt", "too-long"],
)
def test_ingest_422_has_the_same_shape_and_no_name(
    tmp_path: Path, filename: str, error_type: str
) -> None:
    app, settings = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.post("/ingest", json={"filename": filename})

    assert response.status_code == 422
    (item,) = response.json()["detail"]
    assert item["loc"] == ["body", "filename"] and item["type"] == error_type
    assert MARKER not in response.text
    assert str(settings.inbox_dir) not in response.text


def test_openapi_documents_the_422_shape(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)
    spec = app.openapi()
    schemas = spec["components"]["schemas"]

    for path, method in (("/query", "post"), ("/ingest", "post"), ("/status/{job_id}", "get")):
        ref = spec["paths"][path][method]["responses"]["422"]["content"]["application/json"]
        assert ref["schema"]["$ref"].endswith("/ValidationErrorResponse")
    assert set(schemas["ValidationErrorItem"]["properties"]) == {"loc", "msg", "type"}
    assert schemas["IngestRequest"]["properties"]["filename"]["maxLength"] == 255


# --- Task 1.3: /health codes and the short health timeout -------------------------------


def down_with_details(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(
        f"[WinError 10061] refused at {request.url} ({WIN_PATH})", request=request
    )


def read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out reading http://127.0.0.1:11434", request=request)


def server_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": f"boom in {WIN_PATH}"})


@pytest.mark.parametrize(
    ("handler", "reachable", "code"),
    [
        (down_with_details, False, "unavailable"),
        (read_timeout, False, "timeout"),
        (server_error, True, "bad_response"),
        (ollama_ok(installed=("other:1b",)), True, "model_not_found"),
    ],
    ids=["unavailable", "timeout", "bad_response", "model_not_found"],
)
def test_health_reports_fixed_codes_only(
    tmp_path: Path, handler: Any, reachable: bool, code: str
) -> None:
    app, _ = make_app(tmp_path, handler)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    ollama = response.json()["ollama"]
    assert ollama == {
        "reachable": reachable, "model": LLM_MODEL, "model_available": False, "error": code
    }
    assert_clean(response.text, "WinError", "boom", "11434", "ollama pull")


def test_any_other_llm_error_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def failing(settings: Settings, **kwargs: Any) -> Any:
        calls.append(kwargs)
        raise llm_module.LLMError(f"strange failure at {WIN_PATH}")

    monkeypatch.setattr(api_app, "check_ollama", failing)
    client = httpx.Client()
    try:
        result = ollama_health(Settings(_env_file=None), client)
    finally:
        client.close()

    assert (result.reachable, result.error) == (False, "unavailable")
    assert calls == [{"client": client, "timeout": HEALTH_CHECK_TIMEOUT_SECONDS}]


class RecordingOllama:
    """Ollama stand-in that records every httpx.Request (incl. its timeout)."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": LLM_MODEL}]})
        return httpx.Response(200, json=chat_body("Repairs are covered [S1]."))


def test_health_uses_5s_and_answers_keep_the_answer_timeout(tmp_path: Path) -> None:
    assert HEALTH_CHECK_TIMEOUT_SECONDS == 5.0
    ollama = RecordingOllama()

    def factory(settings: Settings) -> httpx.Client:  # like default_http_client
        return httpx.Client(
            transport=httpx.MockTransport(ollama), timeout=settings.llm_timeout_seconds
        )

    app, settings = make_app(tmp_path, factory=factory)

    with TestClient(app) as client:
        ingest(client, settings)
        assert client.get("/health").status_code == 200
        assert client.post("/query", json={"question": "What is covered?"}).status_code == 200

    by_path: dict[str, list[httpx.Request]] = {}
    for request in ollama.requests:
        by_path.setdefault(request.url.path, []).append(request)
    assert settings.llm_timeout_seconds == 120.0
    for path in ("/api/version", "/api/tags"):
        for request in by_path[path]:
            assert request.extensions["timeout"] == httpx.Timeout(5.0).as_dict()
    (chat_request,) = by_path["/api/chat"]
    assert chat_request.extensions["timeout"] == httpx.Timeout(120.0).as_dict()


# --- Task 1.4: job-level error_message --------------------------------------------------


def test_job_error_message_is_the_type_only() -> None:
    assert job_error_message(OSError(f"[WinError 5] {WIN_PATH}")) == "OSError (see logs)"


def test_crashed_job_shows_only_the_type_and_logs_the_details(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    error = RuntimeError(f"Cannot list inbox {WIN_PATH}: [WinError 5] Access is denied")
    app, _ = make_app(tmp_path, runner=FakeRunner(error=error))

    with caplog.at_level(logging.ERROR, logger="rag_pipeline.api.jobs"):
        with TestClient(app) as client:
            job_id = client.post("/ingest/scan").json()["job_id"]
            response = client.get(f"/status/{job_id}")

    job = response.json()
    assert job["status"] == "failed"
    assert job["error_message"] == "RuntimeError (see logs)"
    assert_clean(response.text, "WinError", "Access is denied")
    crash = [r for r in caplog.records if "crashed" in r.getMessage()]
    assert len(crash) == 1 and crash[0].exc_info is not None
    assert WIN_PATH in caplog.text


# --- Task 1.5: every HTTPException detail in app.py is fixed text -----------------------


def test_http_exception_details_in_app_are_fixed_text() -> None:
    tree = ast.parse(Path(api_app.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "HTTPException"
    ]

    # /ingest 404, /query mapped errors, /status 404 (x2), /query 429 busy + per-minute (C1)
    assert len(calls) == 6
    for call in calls:
        assert not call.args, "detail must be a keyword"
        detail = next(k.value for k in call.keywords if k.arg == "detail")
        # A module constant or the fixed text from the QUERY_ERRORS table; never an f-string.
        assert isinstance(detail, (ast.Name, ast.Constant)), ast.dump(detail)


# --- Task 2.1: body size limit -----------------------------------------------------------


def test_body_over_the_limit_is_413_before_any_work(tmp_path: Path) -> None:
    ollama = RecordingOllama()
    app, settings = make_app(
        tmp_path, factory=lambda s: httpx.Client(transport=httpx.MockTransport(ollama))
    )
    body = json.dumps({"question": MARKER + "x" * settings.api_max_body_bytes}).encode()

    with TestClient(app) as client:
        response = client.post(
            "/query", content=body, headers={"content-type": "application/json"}
        )

    assert settings.api_max_body_bytes == 65536
    assert response.status_code == 413
    assert response.json() == {"detail": BODY_TOO_LARGE}
    assert MARKER not in response.text
    assert not [r for r in ollama.requests if r.url.path == "/api/chat"]


def test_chunked_body_over_the_limit_is_413(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, api_max_body_bytes=2048)

    def chunks() -> Iterator[bytes]:
        yield b'{"question": "'
        for _ in range(10):
            yield b"x" * 500
        yield b'"}'

    with TestClient(app) as client:
        response = client.post(
            "/query", content=chunks(), headers={"content-type": "application/json"}
        )

    assert "content-length" not in {k.lower() for k in response.request.headers}
    assert response.status_code == 413
    assert response.json() == {"detail": BODY_TOO_LARGE}


def test_body_limit_follows_the_setting(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, api_max_body_bytes=2048)

    with TestClient(app) as client:
        small = client.post("/ingest", json={"filename": "a" * 200 + ".pdf"})
        big = client.post("/ingest", json={"filename": "a" * 3000 + ".pdf"})

    assert small.status_code == 404  # under the limit: reaches the route
    assert big.status_code == 413


def test_invalid_content_length_is_400(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    client = raw_request(app, "127.0.0.1", [(b"content-length", b"12abc")], b"{}")

    assert client.status == 400
    assert json.loads(client.text) == {"detail": INVALID_CONTENT_LENGTH}
    assert client.receive_calls == 0


# --- Task 2.3: docs routes ----------------------------------------------------------------


@pytest.mark.parametrize("enabled", [False, True])
def test_docs_routes_follow_the_setting(tmp_path: Path, enabled: bool) -> None:
    app, _ = make_app(tmp_path, api_docs_enabled=enabled)

    with TestClient(app) as client:
        codes = [client.get(path).status_code for path in ("/docs", "/redoc", "/openapi.json")]

    assert codes == ([200, 200, 200] if enabled else [404, 404, 404])
    assert app.openapi()["paths"]  # the schema itself is still built in code


def test_docs_are_disabled_by_default() -> None:
    assert Settings(_env_file=None).api_docs_enabled is False


# --- Task 2.4: trusted hosts ---------------------------------------------------------------


def test_default_allowed_hosts_accept_what_n8n_sends(tmp_path: Path) -> None:
    runner = FakeRunner()
    app, _ = make_app(tmp_path, runner=runner, api_allowed_hosts=DEFAULT_HOSTS)

    # n8n calls http://127.0.0.1:8000 (Host: 127.0.0.1:8000).
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        health = client.get("/health")
        scan = client.post("/ingest/scan")
        local = client.get("/health", headers={"host": "localhost:8000"})

    assert DEFAULT_HOSTS == ["127.0.0.1", "localhost"]
    assert health.status_code == 200 and local.status_code == 200
    assert scan.status_code == 202 and len(runner.calls) == 1


@pytest.mark.parametrize("host", ["testserver", "evil.example", "127.0.0.1.evil.example", "[::1]"])
def test_other_hosts_are_400_with_a_fixed_body(tmp_path: Path, host: str) -> None:
    runner = FakeRunner()
    app, _ = make_app(tmp_path, runner=runner, api_allowed_hosts=DEFAULT_HOSTS)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post("/ingest/scan", headers={"host": host})

    assert response.status_code == 400
    assert response.text == "Invalid host header"
    assert runner.calls == []


# --- Task 2.6: middleware order -------------------------------------------------------------


def test_bad_host_with_a_huge_body_is_refused_without_reading_it(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, api_allowed_hosts=DEFAULT_HOSTS)

    client = raw_request(app, "evil.example", [(b"content-length", b"1000000000")])

    assert client.status == 400  # TrustedHost runs first (see create_app)
    assert client.receive_calls == 0


def test_good_host_with_a_huge_body_is_413_without_reading_it(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, api_allowed_hosts=DEFAULT_HOSTS)

    client = raw_request(app, "127.0.0.1:8000", [(b"content-length", b"1000000000")])

    assert client.status == 413
    assert json.loads(client.text) == {"detail": BODY_TOO_LARGE}
    assert client.receive_calls == 0
