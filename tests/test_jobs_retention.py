"""Phase 12 Step B2: jobs retention (StatusStore.prune_finished_jobs and its callers).

Every time comes from an injected clock: the store's ``clock`` argument, or
``rag_pipeline.status_db._utc_now`` patched for the store the app builds.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_pipeline import status_db
from rag_pipeline.api.app import create_app
from rag_pipeline.api.jobs import prune_old_jobs
from rag_pipeline.config import Settings
from rag_pipeline.status_db import (
    JobKind,
    JobStatus,
    StatusStore,
    StatusStoreError,
)
from tests.test_api_app import ClientFactory, SpyLoader, ollama_ok, settings_for
from tests.test_api_jobs import FakeRunner

T0 = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
DOC = "d" * 64


class FakeClock:
    """A clock that only moves when told to."""

    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store(tmp_path: Path, clock: FakeClock) -> StatusStore:
    status_store = StatusStore(tmp_path / "state" / "status.db", clock=clock)
    status_store.initialize()
    return status_store


def finished_job(store: StatusStore, clock: FakeClock, at: datetime, *, ok: bool = True) -> str:
    """A scan job that finished at ``at`` (succeeded, or failed when not ``ok``)."""
    clock.now = at
    job, created = store.create_job_or_get_active(JobKind.SCAN)
    assert created
    store.mark_job_running(job.job_id)
    if ok:
        store.mark_job_succeeded(job.job_id, {"files": []})
    else:
        store.mark_job_failed(job.job_id, "RuntimeError (see logs)")
    return job.job_id


def job_ids(store: StatusStore) -> set[str]:
    with sqlite3.connect(store.path) as conn:
        return {row[0] for row in conn.execute("SELECT job_id FROM jobs")}


def document_rows(store: StatusStore) -> list[tuple[Any, ...]]:
    with sqlite3.connect(store.path) as conn:
        return conn.execute("SELECT * FROM documents ORDER BY doc_id").fetchall()


def add_documents(store: StatusStore, clock: FakeClock) -> None:
    clock.now = T0 - timedelta(days=400)  # older than any cutoff used here
    store.register_document(DOC, "old.pdf")
    store.mark_processing(DOC)
    store.mark_failed(DOC, "PdfExtractionError: broken")
    store.register_document("e" * 64, "new.pdf")


# --- StatusStore.prune_finished_jobs --------------------------------------------------


def test_prunes_only_finished_jobs_older_than_the_cutoff(
    store: StatusStore, clock: FakeClock
) -> None:
    old_ok = finished_job(store, clock, T0 - timedelta(days=10))
    old_failed = finished_job(store, clock, T0 - timedelta(days=9), ok=False)
    at_cutoff = finished_job(store, clock, T0 - timedelta(days=7))
    recent = finished_job(store, clock, T0 - timedelta(days=1))

    deleted = store.prune_finished_jobs(T0 - timedelta(days=7))

    assert deleted == 2
    assert job_ids(store) == {at_cutoff, recent}  # strictly older only
    assert old_ok not in job_ids(store) and old_failed not in job_ids(store)


@pytest.mark.parametrize("state", [JobStatus.QUEUED, JobStatus.RUNNING])
def test_active_jobs_are_never_pruned_however_old(
    store: StatusStore, clock: FakeClock, state: JobStatus
) -> None:
    clock.now = T0 - timedelta(days=3650)
    job, _ = store.create_job_or_get_active(JobKind.INGEST, target="a.pdf")
    if state is JobStatus.RUNNING:
        store.mark_job_running(job.job_id)

    assert store.prune_finished_jobs(T0 + timedelta(days=3650)) == 0
    assert job_ids(store) == {job.job_id}


def test_an_active_row_with_a_finished_at_is_still_kept(
    store: StatusStore, clock: FakeClock
) -> None:
    clock.now = T0 - timedelta(days=3650)
    job, _ = store.create_job_or_get_active(JobKind.SCAN)
    store.mark_job_running(job.job_id)
    with sqlite3.connect(store.path) as conn:  # inconsistent row: the status decides
        conn.execute(
            "UPDATE jobs SET finished_at = ? WHERE job_id = ?",
            ((T0 - timedelta(days=3650)).isoformat(timespec="microseconds"), job.job_id),
        )

    assert store.prune_finished_jobs(T0) == 0
    assert job_ids(store) == {job.job_id}


def test_documents_are_byte_identical_after_pruning(
    store: StatusStore, clock: FakeClock
) -> None:
    add_documents(store, clock)
    finished_job(store, clock, T0 - timedelta(days=30))
    before = document_rows(store)

    assert store.prune_finished_jobs(T0) == 1
    assert document_rows(store) == before
    assert len(before) == 2


def test_schema_version_stays_2(store: StatusStore, clock: FakeClock) -> None:
    finished_job(store, clock, T0 - timedelta(days=30))

    store.prune_finished_jobs(T0)

    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert indexes == {
        "idx_documents_status", "idx_jobs_status", "idx_jobs_one_active",
        "sqlite_autoindex_documents_1", "sqlite_autoindex_jobs_1",
    }


def test_nothing_to_prune_returns_zero_and_logs_nothing(
    store: StatusStore, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    finished_job(store, clock, T0)

    with caplog.at_level(logging.INFO, logger="rag_pipeline.status_db"):
        assert store.prune_finished_jobs(T0 - timedelta(days=7)) == 0

    assert "Pruned" not in caplog.text


def test_naive_cutoff_is_refused(store: StatusStore) -> None:
    with pytest.raises(StatusStoreError, match="timezone-aware"):
        store.prune_finished_jobs(datetime(2026, 1, 1))


def test_cutoff_in_another_timezone_is_converted(store: StatusStore, clock: FakeClock) -> None:
    finished_job(store, clock, T0 - timedelta(hours=2))
    plus_five = timezone(timedelta(hours=5))

    # T0 - 1 h, written as local time UTC+5: the job (T0 - 2 h) is older.
    assert store.prune_finished_jobs((T0 - timedelta(hours=1)).astimezone(plus_five)) == 1


def test_current_time_uses_the_clock(store: StatusStore, clock: FakeClock) -> None:
    clock.now = datetime(2030, 5, 6, 7, 8, 9, tzinfo=timezone(timedelta(hours=5)))

    assert store.current_time() == datetime(2030, 5, 6, 2, 8, 9, tzinfo=timezone.utc)


def test_current_time_refuses_a_naive_clock(tmp_path: Path) -> None:
    naive = StatusStore(tmp_path / "s.db", clock=lambda: datetime(2026, 1, 1))

    with pytest.raises(StatusStoreError, match="naive"):
        naive.current_time()


# --- prune_old_jobs (the helper used by startup and jobs) ------------------------------


def test_prune_old_jobs_uses_the_store_clock_and_the_retention(
    store: StatusStore, clock: FakeClock
) -> None:
    eight_days = finished_job(store, clock, T0 - timedelta(days=8))
    six_days = finished_job(store, clock, T0 - timedelta(days=6))
    clock.now = T0

    assert prune_old_jobs(store, 7) == 1
    assert job_ids(store) == {six_days}
    assert eight_days not in job_ids(store)


def test_prune_failure_is_a_warning_and_never_raises(
    store: StatusStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def locked(self: StatusStore, older_than: datetime) -> int:
        raise StatusStoreError("database is locked")

    monkeypatch.setattr(StatusStore, "prune_finished_jobs", locked)

    with caplog.at_level(logging.WARNING, logger="rag_pipeline.api.jobs"):
        assert prune_old_jobs(store, 7) is None

    (record,) = [r for r in caplog.records if r.name == "rag_pipeline.api.jobs"]
    assert record.levelno == logging.WARNING and "database is locked" in record.getMessage()


# --- in the API: at startup and after every job ------------------------------------------


@pytest.fixture
def app_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """The clock of every StatusStore built without an explicit clock (incl. the app's)."""
    fake = FakeClock()
    monkeypatch.setattr(status_db, "_utc_now", fake)
    return fake


def make_app(tmp_path: Path, runner: Any, **overrides: Any) -> tuple[Any, Settings]:
    settings = settings_for(tmp_path, **overrides)
    app = create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=ClientFactory(ollama_ok()),
        inbox_runner=runner,
        configure_logging=False,
    )
    return app, settings


def seeded_store(settings: Settings, clock: FakeClock) -> StatusStore:
    store = StatusStore(settings.status_db_path, clock=clock)
    store.initialize()
    return store


def test_startup_prunes_old_jobs_but_keeps_recovered_ones(
    tmp_path: Path, app_clock: FakeClock
) -> None:
    app, settings = make_app(tmp_path, FakeRunner())
    store = seeded_store(settings, app_clock)
    old = finished_job(store, app_clock, T0 - timedelta(days=8))
    recent = finished_job(store, app_clock, T0 - timedelta(days=2))
    app_clock.now = T0 - timedelta(days=30)
    interrupted, _ = store.create_job_or_get_active(JobKind.SCAN)  # left queued, 30 days old
    app_clock.now = T0

    with TestClient(app) as client:
        statuses = {
            job_id: client.get(f"/status/{job_id}").status_code
            for job_id in (old, recent, interrupted.job_id)
        }
        recovered = client.get(f"/status/{interrupted.job_id}").json()

    assert statuses == {old: 404, recent: 200, interrupted.job_id: 200}
    assert recovered["status"] == "failed"  # recovered at startup, finished "now": kept


def test_a_finished_job_prunes_old_ones_and_stays_readable(
    tmp_path: Path, app_clock: FakeClock
) -> None:
    """n8n polls GET /status/{job_id} right after the job finished: it must still be there."""
    runner = FakeRunner()
    app, settings = make_app(tmp_path, runner)

    with TestClient(app) as client:
        store = seeded_store(settings, app_clock)
        old = finished_job(store, app_clock, T0 - timedelta(days=10))
        app_clock.now = T0
        started = client.post("/ingest/scan").json()
        job = client.get(f"/status/{started['job_id']}")
        gone = client.get(f"/status/{old}")

    assert job.status_code == 200 and job.json()["status"] == "succeeded"
    assert gone.status_code == 404
    assert len(runner.calls) == 1


def test_a_failed_job_also_prunes_and_stays_readable(
    tmp_path: Path, app_clock: FakeClock
) -> None:
    app, settings = make_app(tmp_path, FakeRunner(error=RuntimeError("boom")))

    with TestClient(app) as client:
        store = seeded_store(settings, app_clock)
        old = finished_job(store, app_clock, T0 - timedelta(days=10))
        app_clock.now = T0
        job_id = client.post("/ingest/scan").json()["job_id"]
        job = client.get(f"/status/{job_id}").json()
        gone = client.get(f"/status/{old}").status_code

    assert job["status"] == "failed" and gone == 404


def test_retention_setting_is_used(tmp_path: Path, app_clock: FakeClock) -> None:
    app, settings = make_app(tmp_path, FakeRunner(), job_retention_days=30)

    with TestClient(app) as client:
        store = seeded_store(settings, app_clock)
        ten_days = finished_job(store, app_clock, T0 - timedelta(days=10))
        app_clock.now = T0
        client.post("/ingest/scan")
        kept = client.get(f"/status/{ten_days}").status_code

    assert kept == 200


def test_prune_failure_never_fails_a_job_or_startup(
    tmp_path: Path,
    app_clock: FakeClock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def locked(self: StatusStore, older_than: datetime) -> int:
        raise StatusStoreError("database is locked")

    monkeypatch.setattr(StatusStore, "prune_finished_jobs", locked)
    app, _ = make_app(tmp_path, FakeRunner())

    with caplog.at_level(logging.WARNING, logger="rag_pipeline.api.jobs"):
        with TestClient(app) as client:  # startup prune fails: server still starts
            health = client.get("/health").status_code
            started = client.post("/ingest/scan")
            job = client.get(f"/status/{started.json()['job_id']}").json()

    warnings = [r for r in caplog.records if "Pruning finished jobs failed" in r.getMessage()]
    assert health == 200 and started.status_code == 202
    assert job["status"] == "succeeded"
    assert len(warnings) == 2  # once at startup, once after the job
    assert all(r.levelno == logging.WARNING for r in warnings)


# --- setting -------------------------------------------------------------------------------


def test_job_retention_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).job_retention_days == 7
    monkeypatch.setenv("RAG_JOB_RETENTION_DAYS", "1")
    assert Settings(_env_file=None).job_retention_days == 1


@pytest.mark.parametrize("bad", ["0", "-3"])
def test_too_small_job_retention_raises(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JOB_RETENTION_DAYS", bad)

    with pytest.raises(ValidationError, match="RAG_JOB_RETENTION_DAYS must be >= 1"):
        Settings(_env_file=None)
