"""Tests for rag_pipeline.api.limits (pure ASGI, no FastAPI app, no server)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from rag_pipeline.api.limits import (
    BODY_TOO_LARGE,
    INVALID_CONTENT_LENGTH,
    BodySizeLimitMiddleware,
    BodyTooLargeError,
    InvalidContentLengthError,
    parse_content_length,
)

Message = dict[str, Any]
LIMIT = 1024


# --- helpers ---------------------------------------------------------------------------


def http_scope(path: str = "/query", headers: list[tuple[bytes, bytes]] | None = None) -> Message:
    return {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers or [],
    }


class Client:
    """Feeds body chunks to the app and records what the app sent and read."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.pending = [
            {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
            for i, chunk in enumerate(chunks)
        ] or [{"type": "http.request", "body": b"", "more_body": False}]
        self.receive_calls = 0
        self.sent: list[Message] = []

    async def receive(self) -> Message:
        self.receive_calls += 1
        if self.pending:
            return self.pending.pop(0)
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int:
        return int(next(m for m in self.sent if m["type"] == "http.response.start")["status"])

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent if m["type"] == "http.response.body")


class EchoApp:
    """Inner ASGI app: reads the whole body, answers 200 with its length."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, scope: Message, receive: Any, send: Any) -> None:
        self.calls += 1
        size = 0
        while True:
            message = await receive()
            size += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(size).encode()})


def run(
    middleware: BodySizeLimitMiddleware, scope: Message, client: Client
) -> None:
    asyncio.run(middleware(scope, client.receive, client.send))  # type: ignore[arg-type]


def limited(app: Any = None, **kwargs: Any) -> tuple[BodySizeLimitMiddleware, Any]:
    inner = app if app is not None else EchoApp()
    return BodySizeLimitMiddleware(inner, default_max_bytes=LIMIT, **kwargs), inner


# --- parse_content_length ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [([], None), ([b"0"], 0), ([b"1024"], 1024), ([b" 12 "], 12), ([b"7", b"7"], 7),
     ([b"7, 7"], 7)],
    ids=["absent", "zero", "plain", "spaces", "repeated-same", "list-same"],
)
def test_parse_content_length_accepts(values: list[bytes], expected: int | None) -> None:
    assert parse_content_length(values) == expected


@pytest.mark.parametrize(
    "values",
    [[b""], [b"-1"], [b"+5"], [b"1e3"], [b"abc"], [b"1 2"], [b"5", b"6"], [b"5,6"], [b"5,"],
     [b"\xd9\xa1"]],
    ids=["empty", "negative", "plus", "exp", "letters", "inner-space", "differ", "list-differ",
         "trailing-comma", "non-ascii-digit"],
)
def test_parse_content_length_rejects(values: list[bytes]) -> None:
    with pytest.raises(InvalidContentLengthError):
        parse_content_length(values)


# --- Content-Length checks (before the body is read) -----------------------------------


def test_declared_length_over_the_limit_is_413_without_reading_the_body() -> None:
    middleware, inner = limited()
    client = Client([b"x" * (LIMIT + 1)])

    run(middleware, http_scope(headers=[(b"content-length", str(LIMIT + 1).encode())]), client)

    assert client.status == 413
    assert json.loads(client.body) == {"detail": BODY_TOO_LARGE}
    assert inner.calls == 0 and client.receive_calls == 0


@pytest.mark.parametrize("value", [b"abc", b"-5", b"5, 6", b""])
def test_invalid_content_length_is_400_without_reading_the_body(value: bytes) -> None:
    middleware, inner = limited()
    client = Client([b"{}"])

    run(middleware, http_scope(headers=[(b"Content-Length", value)]), client)

    assert client.status == 400
    assert json.loads(client.body) == {"detail": INVALID_CONTENT_LENGTH}
    assert inner.calls == 0 and client.receive_calls == 0


def test_body_exactly_at_the_limit_passes() -> None:
    middleware, inner = limited()
    client = Client([b"x" * LIMIT])

    run(middleware, http_scope(headers=[(b"content-length", str(LIMIT).encode())]), client)

    assert client.status == 200 and client.body == str(LIMIT).encode()
    assert inner.calls == 1


# --- streamed bodies without Content-Length --------------------------------------------


def test_streamed_body_over_the_limit_is_413() -> None:
    middleware, inner = limited()
    client = Client([b"x" * 600, b"x" * 600])  # 1200 > 1024, no Content-Length

    run(middleware, http_scope(), client)

    assert client.status == 413
    assert json.loads(client.body) == {"detail": BODY_TOO_LARGE}
    assert inner.calls == 1
    assert client.receive_calls == 2  # stopped at the chunk that passed the limit


def test_streamed_body_at_the_limit_passes() -> None:
    middleware, _ = limited()
    client = Client([b"x" * 512, b"x" * 512])

    run(middleware, http_scope(), client)

    assert client.status == 200 and client.body == b"1024"


def test_understated_content_length_is_still_counted() -> None:
    middleware, _ = limited()
    client = Client([b"x" * 2000])

    run(middleware, http_scope(headers=[(b"content-length", b"10")]), client)

    assert client.status == 413


def test_overflow_after_the_response_started_is_re_raised() -> None:
    async def early_responder(scope: Message, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    middleware, _ = limited(early_responder)
    client = Client([b"x" * (LIMIT + 1)])

    with pytest.raises(BodyTooLargeError):
        run(middleware, http_scope(), client)
    assert [m["type"] for m in client.sent] == ["http.response.start"]


def test_body_too_large_error_is_a_413_http_exception() -> None:
    from starlette.exceptions import HTTPException

    error = BodyTooLargeError()

    assert isinstance(error, HTTPException)
    assert (error.status_code, error.detail) == (413, BODY_TOO_LARGE)


# --- per-path limits and other scopes ---------------------------------------------------


def test_path_limits_override_the_default_for_that_path_only() -> None:
    middleware, _ = limited(path_limits={"/big": 4096})
    big, other = Client([b"x" * 3000]), Client([b"x" * 3000])

    run(middleware, http_scope("/big", [(b"content-length", b"3000")]), big)
    run(middleware, http_scope("/query", [(b"content-length", b"3000")]), other)

    assert big.status == 200 and other.status == 413
    assert middleware.limit_for(http_scope("/big")) == 4096
    assert middleware.limit_for(http_scope("/big/x")) == LIMIT  # exact match only


@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
def test_non_http_scopes_pass_through(scope_type: str) -> None:
    seen: list[str] = []

    async def inner(scope: Message, receive: Callable[[], Awaitable[Any]], send: Any) -> None:
        seen.append(scope["type"])

    middleware = BodySizeLimitMiddleware(inner, default_max_bytes=LIMIT)  # type: ignore[arg-type]
    client = Client([])
    asyncio.run(middleware({"type": scope_type}, client.receive, client.send))  # type: ignore[arg-type]

    assert seen == [scope_type]


@pytest.mark.parametrize("bad", [-1, True, 1.5, "10"])
def test_invalid_limits_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="body size limits"):
        BodySizeLimitMiddleware(EchoApp(), default_max_bytes=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="body size limits"):
        BodySizeLimitMiddleware(EchoApp(), default_max_bytes=LIMIT, path_limits={"/x": bad})
