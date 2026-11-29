"""Shared pytest fixtures."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from rag_pipeline.config import get_settings

#: TestClient's own default is "http://testserver"; since Phase 13 Step C1 the
#: exposure gate treats every Host except 127.0.0.1 / localhost as REMOTE, so the
#: tests talk to the app the way the browser UI and n8n do: as 127.0.0.1.
LOCAL_BASE_URL = "http://127.0.0.1"
_ORIGINAL_TESTCLIENT_INIT = TestClient.__init__


@pytest.fixture(autouse=True)
def local_testclient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``TestClient(app)`` send ``Host: 127.0.0.1`` unless a base_url is given."""

    def init(self: TestClient, app: object, base_url: str = LOCAL_BASE_URL, *args: object,
             **kwargs: object) -> None:
        _ORIGINAL_TESTCLIENT_INIT(self, app, base_url, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(TestClient, "__init__", init)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove RAG_* environment variables and clear the settings cache."""
    for name in list(os.environ):
        if name.upper().startswith("RAG_"):
            monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
