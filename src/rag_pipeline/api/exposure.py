"""Public/local exposure gate (pure ASGI middleware, Phase 13 Step C1).

Over a public tunnel only the question endpoint may be reached. A request is
LOCAL only when :func:`is_local_request` says so; everything else is REMOTE
(fail closed):

* the ``Host`` header's hostname (port stripped, case-insensitive) is exactly
  ``127.0.0.1`` or ``localhost`` (one Host header; ``[::1]``, ``0.0.0.0`` and
  every other name count as remote), AND
* none of :data:`PROXY_HEADERS` is present (any value, even empty): Cloudflare
  adds ``cf-*`` / ``cdn-loop`` headers and proxies add forwarding headers, so
  a request that carries them came through a proxy even if its Host looks
  local.

``request.client.host`` is never used: uvicorn's proxy-header handling lets
any local caller rewrite it with ``X-Forwarded-For``.

Remote requests may reach only :data:`PUBLIC_ROUTES`; anything else gets 404
``{"detail": "Not Found"}`` from the gate itself, so the app never runs for
it (no body read, no job, no admin attempt counted, no file written). One
WARNING per refused request names the method and path only (never the query
string, headers or body). A remote request that is let through is marked in
its scope (:data:`REMOTE_SCOPE_KEY`), so routes can tell (``/health`` answers
remote callers with the status only; ``/query`` applies the public limit).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

#: Hostnames that may be local (after stripping the port, lower case).
LOCAL_HOSTNAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost"})

#: Any of these request headers makes a request remote (lower-case names).
PROXY_HEADERS: frozenset[bytes] = frozenset({
    b"cf-connecting-ip", b"cf-ray", b"cf-visitor", b"cdn-loop", b"cf-ipcountry",
    b"x-forwarded-for", b"x-forwarded-host", b"forwarded",
})

#: (method, path) pairs a remote request may reach.
PUBLIC_ROUTES: frozenset[tuple[str, str]] = frozenset({
    ("POST", "/query"),
    ("OPTIONS", "/query"),  # CORS preflight
    ("GET", "/health"),
})

#: Scope key set to True on remote requests that the gate lets through.
REMOTE_SCOPE_KEY = "rag_pipeline.remote"

NOT_FOUND = "Not Found"
#: Longest path written to the log for a refused request.
MAX_LOGGED_PATH_CHARS = 200


def hostname_from_host_header(value: str) -> str | None:
    """Lower-case hostname of a Host header value (port removed); None if unusable.

    Bracketed IPv6 literals ("[::1]:8000") return the bracketed text; they are
    never local.
    """
    host = value.strip().lower()
    if not host:
        return None
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end != -1 else None
    name, separator, port = host.rpartition(":")
    if separator and port.isdigit():
        return name or None
    return None if ":" in host else host


def _header_values(headers: Iterable[tuple[bytes, bytes]], name: bytes) -> list[bytes]:
    return [value for key, value in headers if key.lower() == name]


def is_local_request(scope: Scope) -> bool:
    """True only for a request to 127.0.0.1 / localhost without any proxy header."""
    headers = list(scope.get("headers", []))
    if any(key.lower() in PROXY_HEADERS for key, _ in headers):
        return False
    hosts = _header_values(headers, b"host")
    if len(hosts) != 1:
        return False
    hostname = hostname_from_host_header(hosts[0].decode("latin-1"))
    return hostname in LOCAL_HOSTNAMES


def is_remote(request: Request) -> bool:
    """True when the gate marked this request as remote."""
    return bool(request.scope.get(REMOTE_SCOPE_KEY, False))


class ExposureGateMiddleware:
    """Let remote requests reach only :data:`PUBLIC_ROUTES` (see module docs)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        if is_local_request(scope):
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "WEBSOCKET") if scope["type"] == "http" else "WEBSOCKET"
        path = scope.get("path", "")
        if scope["type"] == "http" and (method, path) in PUBLIC_ROUTES:
            scope[REMOTE_SCOPE_KEY] = True
            await self.app(scope, receive, send)
            return
        logger.warning(
            "Refused remote request: %s %r", method, path[:MAX_LOGGED_PATH_CHARS]
        )
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await JSONResponse({"detail": NOT_FOUND}, status_code=404)(scope, receive, send)
