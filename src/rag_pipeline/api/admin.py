"""Admin access: one shared password, stored only as a scrypt hash.

Hash format (setting ``RAG_ADMIN_PASSWORD_HASH``)::

    scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>

with the fixed parameters n=2**14, r=8, p=1, a 16-byte random salt and a
32-byte key (standard base64). :func:`parse_password_hash` validates it when
the settings load; :func:`make_password_hash` creates one
(``scripts/make_admin_hash.py``).

Every admin request sends the password in the ``X-Admin-Password`` header;
:func:`require_admin` (a FastAPI dependency) decides, in this order:

1. no hash configured -> 503 ``Admin access is not configured`` (fail closed);
2. locked out -> 429 ``Too many failed attempts; try again later``, checked
   BEFORE scrypt runs; a correct password does not end an active lockout;
3. header missing -> 401 ``Invalid admin password`` (not counted: no password
   was tried, so a page without the header cannot lock the admin out);
4. scrypt recomputed, compared with :func:`hmac.compare_digest`; wrong -> 401
   with the same text, counted.

The attempt limit (:class:`AttemptLimiter`) is in memory and process-wide (one
uvicorn worker): 5 wrong passwords within 15 minutes lock admin access for 15
minutes. It resets when the server restarts. A correct password outside a
lockout clears the earlier failures.

The password and the header value are never logged, never returned and never
put into an exception message.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

SCHEME = "scrypt"
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32
#: 128 * n * r = 16 MiB is needed; leave headroom over OpenSSL's 32 MiB default.
SCRYPT_MAXMEM = 64 * 1024 * 1024
#: Longer header values are refused as wrong without running scrypt.
MAX_PASSWORD_BYTES = 1024

HEADER_NAME = "X-Admin-Password"
MAX_FAILED_ATTEMPTS = 5
ATTEMPT_WINDOW_SECONDS = 15 * 60
LOCKOUT_SECONDS = 15 * 60

NOT_CONFIGURED = "Admin access is not configured"
INVALID_PASSWORD = "Invalid admin password"
TOO_MANY_ATTEMPTS = "Too many failed attempts; try again later"

#: Seconds from an arbitrary start, only differences matter (tests inject one).
Clock = Callable[[], float]


class PasswordHashFormatError(ValueError):
    """``RAG_ADMIN_PASSWORD_HASH`` is not a valid hash of the fixed format.

    The message never contains the value itself.
    """


@dataclass(frozen=True)
class PasswordHash:
    """A parsed ``scrypt$...`` hash (fixed parameters)."""

    salt: bytes
    key: bytes

    def encode(self) -> str:
        """The settings line value for this hash."""
        salt = base64.b64encode(self.salt).decode("ascii")
        key = base64.b64encode(self.key).decode("ascii")
        return f"{SCHEME}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt}${key}"


def _derive(password: bytes, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password, salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
        maxmem=SCRYPT_MAXMEM, dklen=KEY_BYTES,
    )


def _b64(part: str, expected_len: int, name: str) -> bytes:
    try:
        raw = base64.b64decode(part.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise PasswordHashFormatError(f"{name} is not valid base64") from exc
    if len(raw) != expected_len:
        raise PasswordHashFormatError(f"{name} must be {expected_len} bytes, got {len(raw)}")
    return raw


def parse_password_hash(value: str) -> PasswordHash:
    """Parse and validate ``scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>``.

    Raises:
        PasswordHashFormatError: wrong scheme, parameters, base64 or lengths.
    """
    parts = value.strip().split("$")
    if len(parts) != 6 or parts[0] != SCHEME:
        raise PasswordHashFormatError(
            "expected 'scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>' (6 fields)"
        )
    expected = (str(SCRYPT_N), str(SCRYPT_R), str(SCRYPT_P))
    if tuple(parts[1:4]) != expected:
        raise PasswordHashFormatError(
            f"parameters must be n={SCRYPT_N}, r={SCRYPT_R}, p={SCRYPT_P}"
        )
    return PasswordHash(
        salt=_b64(parts[4], SALT_BYTES, "salt"), key=_b64(parts[5], KEY_BYTES, "hash")
    )


def make_password_hash(password: str, *, salt: bytes | None = None) -> str:
    """A new hash line value for ``password`` (UTF-8) with a random 16-byte salt."""
    used_salt = secrets.token_bytes(SALT_BYTES) if salt is None else salt
    if len(used_salt) != SALT_BYTES:
        raise ValueError(f"salt must be {SALT_BYTES} bytes")
    return PasswordHash(salt=used_salt, key=_derive(password.encode("utf-8"), used_salt)).encode()


def verify_password(candidate: bytes, stored: PasswordHash) -> bool:
    """Recompute scrypt for ``candidate`` and compare in constant time."""
    if len(candidate) > MAX_PASSWORD_BYTES:
        return False
    return hmac.compare_digest(_derive(candidate, stored.salt), stored.key)


class AttemptLimiter:
    """In-memory limit on wrong passwords (thread-safe, one process)."""

    def __init__(
        self,
        *,
        max_failures: int = MAX_FAILED_ATTEMPTS,
        window_seconds: float = ATTEMPT_WINDOW_SECONDS,
        lockout_seconds: float = LOCKOUT_SECONDS,
        clock: Clock = time.monotonic,
    ) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: list[float] = []
        self._locked_until: float | None = None

    def is_locked(self) -> bool:
        """True while a lockout is active."""
        with self._lock:
            now = self._clock()
            if self._locked_until is not None and now >= self._locked_until:
                self._locked_until = None
            return self._locked_until is not None

    def record_failure(self) -> bool:
        """Count one wrong password; return True if this starts a lockout."""
        with self._lock:
            now = self._clock()
            self._failures = [t for t in self._failures if now - t < self.window_seconds]
            self._failures.append(now)
            if len(self._failures) >= self.max_failures:
                self._locked_until = now + self.lockout_seconds
                self._failures = []
                return True
            return False

    def record_success(self) -> None:
        """A correct password outside a lockout clears the earlier failures."""
        with self._lock:
            self._failures = []

    def failure_count(self) -> int:
        """Wrong passwords counted in the current window."""
        with self._lock:
            now = self._clock()
            return sum(1 for t in self._failures if now - t < self.window_seconds)


@dataclass
class AdminGuard:
    """What :func:`require_admin` needs: the parsed hash (or None) and the limiter."""

    password_hash: PasswordHash | None
    limiter: AttemptLimiter


def build_admin_guard(hash_value: str | None, *, clock: Clock = time.monotonic) -> AdminGuard:
    """The guard for a validated settings value (``None`` = admin access off)."""
    parsed = None if hash_value is None else parse_password_hash(hash_value)
    return AdminGuard(password_hash=parsed, limiter=AttemptLimiter(clock=clock))


#: Documents the header in OpenAPI; auto_error=False so a missing header is our 401.
admin_password_header = APIKeyHeader(name=HEADER_NAME, auto_error=False)


def require_admin(
    request: Request, password: str | None = Security(admin_password_header)
) -> None:
    """FastAPI dependency: allow the request only with the right admin password."""
    guard: AdminGuard = request.app.state.admin_guard
    if guard.password_hash is None:
        raise HTTPException(status_code=503, detail=NOT_CONFIGURED)
    if guard.limiter.is_locked():
        logger.warning("Admin request refused: locked out after too many failed attempts")
        raise HTTPException(status_code=429, detail=TOO_MANY_ATTEMPTS)
    if password is None:
        raise HTTPException(status_code=401, detail=INVALID_PASSWORD)
    # Starlette decodes header bytes as latin-1: re-encoding gives the bytes sent.
    if not verify_password(password.encode("latin-1"), guard.password_hash):
        locked = guard.limiter.record_failure()
        logger.warning(
            "Admin authentication failed on %s %s%s",
            request.method,
            request.url.path,
            "; admin access locked for 15 minutes" if locked else "",
        )
        raise HTTPException(status_code=401, detail=INVALID_PASSWORD)
    guard.limiter.record_success()
