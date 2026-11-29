"""Phase 13 Step C1: public/local exposure gate, CORS, /query load limits.

A tunnel request is simulated with Host ``abc-def.trycloudflare.com`` plus
``cf-ray`` / ``cf-connecting-ip`` (the test settings allow
``*.trycloudflare.com``); local requests use Host ``127.0.0.1``
(tests/conftest.py).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_pipeline.answering import AnswerStatus, RagAnswer
from rag_pipeline.api import app as api_app
from rag_pipeline.api.admin import make_password_hash
from rag_pipeline.api.app import create_app
from rag_pipeline.api.exposure import (
    PROXY_HEADERS,
    PUBLIC_ROUTES,
    hostname_from_host_header,
    is_local_request,
)
from rag_pipeline.api.query_limits import BUSY, ConcurrencyLimit, SlidingWindowLimit
from rag_pipeline.config import Settings
from rag_pipeline.llm import LLMTimeoutError
from tests.test_api_app import ClientFactory, SpyLoader, settings_for
from tests.test_api_query import FakeOllama, chat_body, ingest, replying

TUNNEL = {
    "Host": "abc-def.trycloudflare.com",
    "cf-ray": "8f1c2d3e4f5a6b7c-AMS",
    "cf-connecting-ip": "203.0.113.7",
}
PASSWORD = "correct horse battery staple"
QUESTION = "What does ZEBRA-EXPOSURE-4411 say about warranty?"
ORIGIN = "https://example.vercel.app"


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_app(
    tmp_path: Path, ollama: Any = None, *, query_clock: Any = None, **overrides: Any
) -> tuple[Any, Settings]:
    values: dict[str, Any] = {
        "inbox_dir": tmp_path / "in",
        "processed_dir": tmp_path / "out" / "processed",
        "failed_dir": tmp_path / "out" / "failed",
        "needs_ocr_dir": tmp_path / "out" / "needs_ocr",
        "admin_password_hash": make_password_hash(PASSWORD, salt=b"0123456789abcdef"),
    }
    values.update(overrides)
    settings = settings_for(tmp_path, **values)
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {} if query_clock is None else {"query_clock": query_clock}
    app = create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=ClientFactory(ollama or replying("Repairs are covered [S1].")),
        configure_logging=False,
        **kwargs,
    )
    return app, settings


def scope_with(headers: list[tuple[bytes, bytes]]) -> dict[str, Any]:
    return {"type": "http", "method": "GET", "path": "/", "headers": headers}


def answer(status: AnswerStatus = AnswerStatus.NOT_FOUND) -> RagAnswer:
    return RagAnswer(
        status=status, answer_text="The answer was not found in the documents.",
        citations=(), sources=(), invalid_citations=(), top_k=5, llm_called=False,
        prompt_tokens=0, completion_tokens=0, load_seconds=0.0, prompt_eval_seconds=0.0,
        eval_seconds=0.0, total_seconds=0.0, truncated=False, thinking_leaked=False,
    )


# --- is_local_request ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "localhost", "LOCALHOST:8000", "127.0.0.1:8001", " localhost "]
)
def test_local_hosts(host: str) -> None:
    assert is_local_request(scope_with([(b"host", host.encode())]))


@pytest.mark.parametrize("header", sorted(PROXY_HEADERS))
@pytest.mark.parametrize("value", [b"203.0.113.7", b""])
def test_any_proxy_header_makes_a_local_host_remote(header: bytes, value: bytes) -> None:
    assert not is_local_request(scope_with([(b"host", b"127.0.0.1:8000"), (header, value)]))
    assert not is_local_request(scope_with([(header.upper(), value), (b"host", b"localhost")]))


@pytest.mark.parametrize(
    "host",
    [
        "abc-def.trycloudflare.com", "[::1]", "[::1]:8000", "::1", "0.0.0.0", "0.0.0.0:8000",
        "evil.example", "127.0.0.1.evil.example", "localhost.evil.example", "127.0.0.2",
        "localhost:", "localhost:abc", "", "   ", "testserver", "127.0.0.1@evil.example",
    ],
)
def test_other_hosts_are_remote(host: str) -> None:
    assert not is_local_request(scope_with([(b"host", host.encode())]))


def test_missing_or_repeated_host_is_remote() -> None:
    assert not is_local_request(scope_with([]))
    assert not is_local_request(scope_with([(b"host", b"127.0.0.1"), (b"host", b"127.0.0.1")]))


def test_client_address_is_ignored() -> None:
    scope = scope_with([(b"host", b"abc-def.trycloudflare.com")])
    scope["client"] = ("127.0.0.1", 50000)  # what cloudflared would look like
    assert not is_local_request(scope)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("LocalHost:8000", "localhost"), ("127.0.0.1", "127.0.0.1"), ("[::1]:80", "[::1]"),
     ("[::1", None), ("a:b:c", None), ("", None), ("host:", None)],
)
def test_hostname_from_host_header(value: str, expected: str | None) -> None:
    assert hostname_from_host_header(value) == expected


def test_public_routes_are_exactly_three() -> None:
    assert PUBLIC_ROUTES == {("POST", "/query"), ("OPTIONS", "/query"), ("GET", "/health")}


# --- remote requests ---------------------------------------------------------------------------

REFUSED = [
    ("GET", "/"), ("GET", "/ui/"), ("GET", "/ui/app.js"), ("GET", "/documents"),
    ("POST", "/upload"), ("POST", "/ingest/scan"), ("POST", "/ingest"),
    ("GET", "/status/0123456789abcdef0123456789abcdef"), ("GET", "/docs"),
    ("GET", "/openapi.json"), ("HEAD", "/health"), ("GET", "/query"), ("PUT", "/query"),
    ("DELETE", "/health"), ("GET", "/nothing"), ("POST", "/query/"), ("GET", "/health/"),
]


@pytest.mark.parametrize(("method", "path"), REFUSED)
def test_remote_non_public_routes_are_404(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, method: str, path: str
) -> None:
    app, _ = make_app(tmp_path, api_docs_enabled=True)

    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        response = client.request(method, path + "?token=SECRET-QS", headers=TUNNEL)

    assert response.status_code == 404
    if method != "HEAD":
        assert response.json() == {"detail": "Not Found"}
    refused = [r.getMessage() for r in caplog.records if "Refused remote request" in r.getMessage()]
    assert refused == [f"Refused remote request: {method} {path!r}"]
    assert "SECRET-QS" not in caplog.text


def test_same_routes_still_work_locally(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        assert client.get("/ui/").status_code == 200
        assert client.get("/", follow_redirects=False).status_code == 307
        assert client.get("/documents").status_code == 401  # reaches the admin check
        assert client.get("/documents", headers={"X-Admin-Password": PASSWORD}).status_code == 200


def test_remote_wrong_passwords_never_count(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        for _ in range(10):
            response = client.get("/documents", headers={**TUNNEL, "X-Admin-Password": "wrong"})
            assert response.status_code == 404
        limiter = app.state.admin_guard.limiter
        assert limiter.failure_count() == 0 and not limiter.is_locked()
        assert client.get("/documents", headers={"X-Admin-Password": PASSWORD}).status_code == 200


def test_remote_scan_creates_no_job(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        assert client.post("/ingest/scan", headers=TUNNEL).status_code == 404
        assert client.post("/ingest/scan", headers=TUNNEL, content="x",
                           ).status_code == 404  # a "simple" cross-site form body too
        store = app.state.pipeline.ingest_context.store
        assert store.get_active_job() is None
        assert client.get("/health").json()["active_job"] is None


def test_remote_upload_writes_nothing_and_reads_no_body(tmp_path: Path) -> None:
    app, settings = make_app(tmp_path)
    receive_calls = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal receive_calls
        receive_calls += 1
        return {"type": "http.request", "body": b"%PDF-1.4 x", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "https", "path": "/upload", "raw_path": b"/upload", "root_path": "",
        "query_string": b"", "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8000),
        "headers": [(b"host", b"abc-def.trycloudflare.com"), (b"cf-ray", b"1"),
                    (b"x-admin-password", PASSWORD.encode()),
                    (b"content-type", b"multipart/form-data; boundary=x"),
                    (b"content-length", b"10")],
    }
    with TestClient(app):
        asyncio.run(app(scope, receive, send))

    assert next(m for m in sent if m["type"] == "http.response.start")["status"] == 404
    assert receive_calls == 0
    assert list(settings.inbox_dir.iterdir()) == []


def test_remote_query_works(tmp_path: Path) -> None:
    app, settings = make_app(tmp_path, replying("Repairs are covered for two years [S1]."))

    with TestClient(app) as client:
        ingest(client, settings)  # local admin-side setup
        response = client.post("/query", json={"question": QUESTION}, headers=TUNNEL)

    assert response.status_code == 200
    assert response.json()["status"] == "answered"


def test_remote_health_is_minimal_and_local_health_unchanged(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        remote = client.get("/health", headers=TUNNEL)
        local = client.get("/health")

    assert remote.status_code == 200
    assert remote.json() == {"status": "ok"}
    assert set(local.json()) == {
        "status", "embedding_model", "collection", "documents", "active_job", "ollama",
    }


def test_remote_health_degraded_when_ollama_down(tmp_path: Path) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    app, _ = make_app(tmp_path, down)  # every Ollama request fails, also the health check
    with TestClient(app) as client:
        body = client.get("/health", headers=TUNNEL).json()

    assert body == {"status": "degraded"}


def test_tunnel_host_without_cloudflare_headers_is_still_remote(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.get("/documents", headers={"Host": "abc-def.trycloudflare.com"})

    assert response.status_code == 404


def test_local_host_with_forwarding_header_is_remote(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.get("/ui/", headers={"X-Forwarded-For": "127.0.0.1"})

    assert response.status_code == 404


def test_bad_host_is_still_400_before_the_gate(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        response = client.post("/query", json={"question": QUESTION},
                               headers={"Host": "evil.example", "cf-ray": "1"})

    assert response.status_code == 400
    assert response.text == "Invalid host header"


# --- CORS ------------------------------------------------------------------------------------------

PREFLIGHT = {"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "content-type"}


def test_cors_off_by_default(tmp_path: Path) -> None:
    assert Settings(_env_file=None).api_cors_origins == []
    app, _ = make_app(tmp_path)

    with TestClient(app) as client:
        preflight = client.options("/query", headers={**TUNNEL, **PREFLIGHT})
        post = client.post("/query", json={"question": "hello"}, headers={**TUNNEL, "Origin": ORIGIN})
        local = client.get("/health", headers={"Origin": ORIGIN})

    for response in (preflight, post, local):
        assert "access-control-allow-origin" not in response.headers
    assert preflight.status_code == 405  # reaches the route: no CORS layer at all
    assert [m.cls.__name__ for m in app.user_middleware] == [
        "TrustedHostMiddleware", "ExposureGateMiddleware", "BodySizeLimitMiddleware",
    ]


def test_cors_with_an_origin(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, api_cors_origins=[ORIGIN])

    with TestClient(app) as client:
        ok = client.options("/query", headers={**TUNNEL, **PREFLIGHT})
        other = client.options("/query", headers={**TUNNEL, **PREFLIGHT, "Origin": "https://evil.example"})
        admin = client.options("/query", headers={**TUNNEL, **PREFLIGHT,
                                                  "Access-Control-Request-Headers": "x-admin-password"})
        post = client.post("/query", json={"question": "hello"}, headers={**TUNNEL, "Origin": ORIGIN})
        refused = client.get("/documents", headers={**TUNNEL, "Origin": ORIGIN})

    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == ORIGIN
    assert "POST" in ok.headers["access-control-allow-methods"]
    assert "x-admin-password" not in ok.headers["access-control-allow-headers"].lower()
    assert ok.headers["access-control-max-age"] == "600"
    assert "access-control-allow-credentials" not in ok.headers
    assert other.status_code == 400 and "access-control-allow-origin" not in other.headers
    assert admin.status_code == 400 and admin.text == "Disallowed CORS headers"
    assert post.status_code == 200 and post.headers["access-control-allow-origin"] == ORIGIN
    assert post.json()["status"] == "smalltalk"
    # The gate's 404 also carries the header, so the browser can read it.
    assert refused.status_code == 404 and refused.headers["access-control-allow-origin"] == ORIGIN
    assert [m.cls.__name__ for m in app.user_middleware] == [
        "TrustedHostMiddleware", "CORSMiddleware", "ExposureGateMiddleware",
        "BodySizeLimitMiddleware",
    ]


@pytest.mark.parametrize(
    "origins",
    [["*"], ["http://example.vercel.app"], ["https://example.vercel.app/"],
     ["https://example.vercel.app/path"], ["https://example.vercel.app:8443"],
     ["https://Example.vercel.app"], [""], ["example.vercel.app"],
     [ORIGIN, "https://*.vercel.app"]],
)
def test_invalid_cors_origins_stop_startup(origins: list[str]) -> None:
    with pytest.raises(ValidationError, match="RAG_API_CORS_ORIGINS"):
        Settings(_env_file=None, api_cors_origins=origins)


def test_cors_origins_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_CORS_ORIGINS", '["https://example.vercel.app","https://a.b.c"]')

    assert Settings(_env_file=None).api_cors_origins == [ORIGIN, "https://a.b.c"]


# --- settings for the limits ---------------------------------------------------------------------


def test_limit_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.query_max_concurrent == 2
    assert settings.public_query_per_minute == 20


@pytest.mark.parametrize("field", ["query_max_concurrent", "public_query_per_minute"])
@pytest.mark.parametrize("bad", [0, -1])
def test_limits_must_be_positive(field: str, bad: int) -> None:
    with pytest.raises(ValidationError, match=f"RAG_{field.upper()}"):
        Settings(_env_file=None, **{field: bad})


def test_default_allowed_hosts_unchanged() -> None:
    assert Settings(_env_file=None).api_allowed_hosts == ["127.0.0.1", "localhost"]
    assert Settings(
        _env_file=None, api_allowed_hosts=["127.0.0.1", "*.trycloudflare.com"]
    ).api_allowed_hosts == ["127.0.0.1", "*.trycloudflare.com"]


# --- pure limit classes ----------------------------------------------------------------------------


def test_concurrency_limit_class() -> None:
    limit = ConcurrencyLimit(2)
    assert limit.try_acquire() and limit.try_acquire()
    assert not limit.try_acquire()
    assert limit.in_use == 2
    limit.release()
    assert limit.try_acquire()
    with pytest.raises(ValueError):
        ConcurrencyLimit(0)


def test_sliding_window_class() -> None:
    clock = FakeClock()
    window = SlidingWindowLimit(3, clock=clock)
    assert [window.try_acquire() for _ in range(3)] == [(True, 0)] * 3
    clock.now += 10.2
    assert window.try_acquire() == (False, 50)  # ceil(60 - 10.2)
    clock.now += 49.8
    assert window.try_acquire() == (True, 0)  # the first event left the window
    assert window.count() == 1
    with pytest.raises(ValueError):
        SlidingWindowLimit(0)


# --- /query concurrency cap --------------------------------------------------------------------


class BlockingAnswer:
    """answer_question stand-in that blocks until released (or raises)."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.release = threading.Event()
        self.error = error
        self.calls = 0

    def __call__(self, question: str, *args: Any, **kwargs: Any) -> RagAnswer:
        self.calls += 1
        if not self.release.wait(timeout=10):
            raise RuntimeError("test did not release")
        if self.error is not None:
            raise self.error
        return answer()


def wait_for(predicate: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.01)


def test_third_concurrent_query_is_429_and_slots_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = BlockingAnswer()
    monkeypatch.setattr(api_app, "answer_question", fake)
    app, _ = make_app(tmp_path)
    results: list[int] = []

    with TestClient(app) as client:
        limit: ConcurrencyLimit = app.state.query_concurrency
        threads = [
            threading.Thread(target=lambda: results.append(
                client.post("/query", json={"question": QUESTION}).status_code))
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        wait_for(lambda: limit.in_use == 2)

        third = client.post("/query", json={"question": QUESTION})
        small = client.post("/query", json={"question": "thanks"})  # small talk: no slot needed

        fake.release.set()
        for thread in threads:
            thread.join(timeout=10)

    assert third.status_code == 429
    assert third.json() == {"detail": BUSY}
    assert third.headers["retry-after"] == "5"
    assert QUESTION not in third.text
    assert small.status_code == 200 and small.json()["status"] == "smalltalk"
    assert sorted(results) == [200, 200]
    assert limit.in_use == 0
    assert fake.calls == 2


@pytest.mark.parametrize(("error", "code"), [(LLMTimeoutError("slow"), 504), (RuntimeError("bug"), 500)])
def test_slot_is_released_after_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, code: int
) -> None:
    fake = BlockingAnswer(error)
    fake.release.set()
    monkeypatch.setattr(api_app, "answer_question", fake)
    app, _ = make_app(tmp_path, query_max_concurrent=1)

    with TestClient(app, raise_server_exceptions=False) as client:
        first = client.post("/query", json={"question": QUESTION})
        second = client.post("/query", json={"question": QUESTION})

    assert first.status_code == code and second.status_code == code  # not 429
    assert app.state.query_concurrency.in_use == 0


# --- remote per-minute window ------------------------------------------------------------------


def test_public_window_limits_remote_queries_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = BlockingAnswer()
    fake.release.set()
    monkeypatch.setattr(api_app, "answer_question", fake)
    clock = FakeClock()
    app, _ = make_app(tmp_path, query_clock=clock)

    with TestClient(app) as client:
        window: SlidingWindowLimit = app.state.public_query_window
        for i in range(20):
            assert client.post("/query", json={"question": QUESTION}, headers=TUNNEL).status_code == 200
            clock.now += 1.0
        # Local and small-talk questions never count.
        for _ in range(5):
            assert client.post("/query", json={"question": QUESTION}).status_code == 200
        assert client.post("/query", json={"question": "hello"}, headers=TUNNEL).status_code == 200
        assert window.count() == 20

        refused = client.post("/query", json={"question": QUESTION}, headers=TUNNEL)
        local = client.post("/query", json={"question": QUESTION})
        clock.now = 1000.0 + 60.0  # the first remote query leaves the window
        again = client.post("/query", json={"question": QUESTION}, headers=TUNNEL)

    assert refused.status_code == 429
    assert refused.json() == {"detail": BUSY}
    assert refused.headers["retry-after"] == "40"  # 1000 + 60 - 1020
    assert QUESTION not in refused.text
    assert local.status_code == 200
    assert again.status_code == 200
    assert fake.calls == 20 + 5 + 1 + 1
    assert app.state.query_concurrency.in_use == 0


def test_busy_refusal_does_not_use_a_window_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = BlockingAnswer()
    monkeypatch.setattr(api_app, "answer_question", fake)
    app, _ = make_app(tmp_path, query_max_concurrent=1, query_clock=FakeClock())

    with TestClient(app) as client:
        worker = threading.Thread(target=lambda: client.post("/query", json={"question": QUESTION}))
        worker.start()
        wait_for(lambda: app.state.query_concurrency.in_use == 1)
        busy = client.post("/query", json={"question": QUESTION}, headers=TUNNEL)
        fake.release.set()
        worker.join(timeout=10)

    assert busy.status_code == 429 and busy.headers["retry-after"] == "5"
    assert app.state.public_query_window.count() == 0


def test_remote_traffic_does_not_change_local_answers(tmp_path: Path) -> None:
    """A local /query answer is byte-identical with and without remote traffic around it."""
    replies = iter(["Repairs are covered for two years [S1]."] * 3)
    ollama = FakeOllama(lambda request: httpx.Response(200, json=chat_body(next(replies))))
    app, settings = make_app(tmp_path, ollama)

    with TestClient(app) as client:
        ingest(client, settings)
        before = client.post("/query", json={"question": QUESTION}).json()
        client.post("/query", json={"question": QUESTION}, headers=TUNNEL)
        after = client.post("/query", json={"question": QUESTION}).json()

    assert before == after
