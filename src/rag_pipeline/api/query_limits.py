"""Load limits for ``POST /query`` (Phase 13 Step C1).

* :class:`ConcurrencyLimit`: at most ``RAG_QUERY_MAX_CONCURRENT`` questions
  are answered at the same time (every caller); a full limit is refused at
  once (non-blocking), never queued.
* :class:`SlidingWindowLimit`: at most ``RAG_PUBLIC_QUERY_PER_MINUTE``
  questions per 60 s from REMOTE callers, all together (a global window: the
  tunnel gives no trustworthy per-client address). Same in-memory, injectable
  clock pattern as :class:`rag_pipeline.api.admin.AttemptLimiter`.

Small-talk replies are answered before either limit is consulted, so they
never count. Both limits are process-wide and reset on restart.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from rag_pipeline.api.admin import Clock

#: Body of every /query 429 (never contains the question).
BUSY = "Server busy, try again shortly"
#: Retry-After for a full concurrency limit, in seconds.
BUSY_RETRY_AFTER_SECONDS = 5
WINDOW_SECONDS = 60.0


class ConcurrencyLimit:
    """A non-blocking counting limit (thread-safe)."""

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an int >= 1, got {limit!r}")
        self.limit = limit
        self._semaphore = threading.BoundedSemaphore(limit)
        self._lock = threading.Lock()
        self._in_use = 0

    def try_acquire(self) -> bool:
        """Take a slot if one is free; never waits."""
        if not self._semaphore.acquire(blocking=False):
            return False
        with self._lock:
            self._in_use += 1
        return True

    def release(self) -> None:
        """Give a slot back (call exactly once per successful try_acquire)."""
        with self._lock:
            self._in_use -= 1
        self._semaphore.release()

    @property
    def in_use(self) -> int:
        """Slots taken right now."""
        with self._lock:
            return self._in_use


class SlidingWindowLimit:
    """At most ``max_events`` accepted events per ``window_seconds`` (thread-safe)."""

    def __init__(
        self,
        max_events: int,
        *,
        window_seconds: float = WINDOW_SECONDS,
        clock: Clock = time.monotonic,
    ) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError(f"max_events must be an int >= 1, got {max_events!r}")
        self.max_events = max_events
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._events: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0] >= self.window_seconds:
            self._events.popleft()

    def try_acquire(self) -> tuple[bool, int]:
        """Record one event if allowed; return (allowed, retry_after_seconds).

        ``retry_after_seconds`` is 0 when allowed, otherwise the whole seconds
        (at least 1) until the oldest event leaves the window.
        """
        with self._lock:
            now = self._clock()
            self._prune(now)
            if len(self._events) < self.max_events:
                self._events.append(now)
                return True, 0
            wait = self._events[0] + self.window_seconds - now
            return False, max(1, math.ceil(wait))

    def count(self) -> int:
        """Events inside the current window."""
        with self._lock:
            self._prune(self._clock())
            return len(self._events)
