"""Request body size limit as a pure ASGI middleware (no extra dependency).

:class:`BodySizeLimitMiddleware` enforces a byte limit on every HTTP request
body, before any route reads it:

* ``Content-Length`` above the limit -> HTTP 413 ``{"detail": "Request body
  too large"}``, sent before the body is read (the app is never called).
* ``Content-Length`` present but not one plain non-negative integer (several
  differing values, signs, spaces inside, letters) -> HTTP 400
  ``{"detail": "Invalid Content-Length header"}``, app never called.
* No ``Content-Length`` (e.g. chunked transfer): the body is counted while it
  streams to the app; once the count passes the limit, the receive call raises
  :class:`BodyTooLargeError` (an ``HTTPException`` with status 413, so
  FastAPI's body parsing passes it through unchanged and answers with the same
  413 body). If it ever escapes the app before a response started, the
  middleware sends the 413 itself.

The limit is chosen per request by :meth:`BodySizeLimitMiddleware.limit_for`:
an exact match in ``path_limits`` wins, otherwise ``default_max_bytes``. A
later route with a bigger body (e.g. an upload) only needs a ``path_limits``
entry, not a new middleware. No path has its own limit yet.

Response bodies are fixed texts: they never echo the header value or the path.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

BODY_TOO_LARGE = "Request body too large"
INVALID_CONTENT_LENGTH = "Invalid Content-Length header"


class BodyTooLargeError(HTTPException):
    """The streamed request body passed the limit (HTTP 413, fixed detail)."""

    def __init__(self) -> None:
        super().__init__(status_code=413, detail=BODY_TOO_LARGE)


class InvalidContentLengthError(ValueError):
    """The ``Content-Length`` header is not one plain non-negative integer."""


def parse_content_length(values: list[bytes]) -> int | None:
    """The declared body length from all ``Content-Length`` header values.

    ``None`` when the header is absent. Repeated headers (or a comma list)
    are accepted only when every value is the same (RFC 9110, 8.6).

    Raises:
        InvalidContentLengthError: any value is not ASCII digits only, or the
            values differ.
    """
    if not values:
        return None
    parts = [part.strip() for value in values for part in value.split(b",")]
    if not parts or any(not part.isdigit() for part in parts):
        raise InvalidContentLengthError("Content-Length is not a non-negative integer")
    lengths = {int(part) for part in parts}
    if len(lengths) != 1:
        raise InvalidContentLengthError("Content-Length values differ")
    return lengths.pop()


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


class BodySizeLimitMiddleware:
    """Reject request bodies larger than the limit for their path (see module docs)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        default_max_bytes: int,
        path_limits: Mapping[str, int] | None = None,
    ) -> None:
        limits = dict(path_limits or {})
        for value in (default_max_bytes, *limits.values()):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"body size limits must be ints >= 0, got {value!r}")
        self.app = app
        self.default_max_bytes = default_max_bytes
        self.path_limits = limits

    def limit_for(self, scope: Scope) -> int:
        """The byte limit for this request: an exact ``path_limits`` match or the default."""
        path = scope.get("path", "")
        return self.path_limits.get(path, self.default_max_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self.limit_for(scope)
        raw = [
            value for name, value in scope.get("headers", []) if name.lower() == b"content-length"
        ]
        try:
            declared = parse_content_length(raw)
        except InvalidContentLengthError as exc:
            logger.warning("Rejected %s %s: %s", scope.get("method"), scope.get("path"), exc)
            await _error(400, INVALID_CONTENT_LENGTH)(scope, receive, send)
            return
        if declared is not None and declared > limit:
            logger.warning(
                "Rejected %s %s: Content-Length %d > limit %d bytes",
                scope.get("method"),
                scope.get("path"),
                declared,
                limit,
            )
            await _error(413, BODY_TOO_LARGE)(scope, receive, send)
            return

        received = 0
        response_started = False

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    logger.warning(
                        "Rejected %s %s: streamed body passed the limit of %d bytes",
                        scope.get("method"),
                        scope.get("path"),
                        limit,
                    )
                    raise BodyTooLargeError()
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except BodyTooLargeError:
            if response_started:
                raise
            await _error(413, BODY_TOO_LARGE)(scope, receive, send)
