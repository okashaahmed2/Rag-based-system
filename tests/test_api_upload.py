"""Phase 12 Step C2: POST /upload (admin only) and the stale *.part cleanup.

tmp_path folders and stores, stub model, mocked Ollama, real tiny PDFs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.testclient import TestClient

from rag_pipeline.api import upload as upload_module
from rag_pipeline.api.admin import INVALID_PASSWORD, NOT_CONFIGURED, TOO_MANY_ATTEMPTS
from rag_pipeline.api.app import create_app
from rag_pipeline.api.limits import BODY_TOO_LARGE
from rag_pipeline.api.upload import (
    NAME_TAKEN,
    NOT_A_PDF,
    SAVED_NOTE,
    NameTakenError,
    NotAPdfError,
    UploadTooLargeError,
    remove_stale_part_files,
    save_upload,
    upload_body_limit,
)
from rag_pipeline.config import Settings
from rag_pipeline.status_db import JobKind
from tests.test_api_admin import HASH, PASSWORD, WRONG, FakeClock
from tests.test_api_app import ClientFactory, SpyLoader, ollama_ok, settings_for
from tests.test_api_ingest import FakeSingleFileRunner
from tests.test_api_query import PAGE_TEXTS, write_pdf

MARKER_NAME = "MARKER-NAME-6620"


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_app(
    tmp_path: Path,
    *,
    runner: Any = None,
    hash_value: str | None = HASH,
    clock: FakeClock | None = None,
    **overrides: Any,
) -> tuple[Any, Settings]:
    settings = settings_for(
        tmp_path,
        inbox_dir=tmp_path / "in",
        processed_dir=tmp_path / "out" / "processed",
        failed_dir=tmp_path / "out" / "failed",
        needs_ocr_dir=tmp_path / "out" / "needs_ocr",
        admin_password_hash=hash_value,
        **overrides,
    )
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {}
    if runner is not None:
        kwargs["single_file_runner"] = runner
    if clock is not None:
        kwargs["admin_clock"] = clock
    app = create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=ClientFactory(ollama_ok()),
        configure_logging=False,
        **kwargs,
    )
    return app, settings


@pytest.fixture(scope="module")
def pdf_bytes(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = write_pdf(tmp_path_factory.mktemp("src") / "manual.pdf", PAGE_TEXTS)
    return path.read_bytes()


def send(
    client: TestClient,
    content: bytes,
    name: str = "manual.pdf",
    password: str | None = PASSWORD,
) -> httpx.Response:
    headers = {} if password is None else {"X-Admin-Password": password}
    return client.post(
        "/upload", files={"file": (name, content, "application/pdf")}, headers=headers
    )


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# --- happy path ---------------------------------------------------------------------------


def test_upload_saves_ingests_and_moves_to_processed(tmp_path: Path, pdf_bytes: bytes) -> None:
    app, settings = make_app(tmp_path)

    with TestClient(app) as client:
        response = send(client, pdf_bytes)
        body = response.json()
        job = client.get(f"/status/{body['job_id']}").json()
        documents = client.get("/documents", headers={"X-Admin-Password": PASSWORD}).json()

    assert response.status_code == 202
    assert body["filename"] == "manual.pdf" and body["status"] == "queued"
    assert body["note"] is None
    assert job["kind"] == "ingest" and job["target"] == "manual.pdf"
    assert job["status"] == "succeeded" and job["summary"]["outcomes"]["done"] == 1
    assert names(settings.inbox_dir) == []  # moved, and no *.part left
    assert names(settings.processed_dir) == ["manual.pdf"]
    assert (settings.processed_dir / "manual.pdf").read_bytes() == pdf_bytes
    (doc,) = documents["documents"]
    assert (doc["filename"], doc["status"]) == ("manual.pdf", "done")


def test_upload_body_may_exceed_the_default_api_limit(tmp_path: Path, pdf_bytes: bytes) -> None:
    runner = FakeSingleFileRunner()
    app, settings = make_app(tmp_path, runner=runner)
    big = pdf_bytes + b"%" + b"0" * 200_000  # > RAG_API_MAX_BODY_BYTES (65536)

    with TestClient(app) as client:
        response = send(client, big, "big.pdf")

    assert settings.api_max_body_bytes == 65536
    assert response.status_code == 202
    assert (settings.inbox_dir / "big.pdf").read_bytes() == big
    assert upload_body_limit(settings.max_pdf_bytes) == settings.max_pdf_bytes + 65536


# --- auth before anything is read or written ---------------------------------------------------


@pytest.mark.parametrize(
    ("hash_value", "password", "status", "detail"),
    [
        (HASH, None, 401, INVALID_PASSWORD),
        (HASH, WRONG, 401, INVALID_PASSWORD),
        (None, PASSWORD, 503, NOT_CONFIGURED),
    ],
    ids=["missing", "wrong", "not-configured"],
)
def test_refused_uploads_write_nothing(
    tmp_path: Path,
    pdf_bytes: bytes,
    hash_value: str | None,
    password: str | None,
    status: int,
    detail: str,
) -> None:
    runner = FakeSingleFileRunner()
    app, settings = make_app(tmp_path, runner=runner, hash_value=hash_value)

    with TestClient(app) as client:
        response = send(client, pdf_bytes, password=password)

    assert response.status_code == status and response.json() == {"detail": detail}
    assert names(settings.inbox_dir) == [] and runner.calls == []


def test_locked_out_upload_writes_nothing(tmp_path: Path, pdf_bytes: bytes) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner(), clock=FakeClock())

    with TestClient(app) as client:
        wrong = [send(client, pdf_bytes, password=WRONG).status_code for _ in range(5)]
        locked = send(client, pdf_bytes, password=PASSWORD)

    assert wrong == [401] * 5
    assert locked.status_code == 429 and locked.json() == {"detail": TOO_MANY_ATTEMPTS}
    assert names(settings.inbox_dir) == []


class RawClient:
    def __init__(self, body: bytes) -> None:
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


def test_password_is_checked_before_the_body_is_read(tmp_path: Path, pdf_bytes: bytes) -> None:
    """FastAPI parses declared body parameters before dependencies: /upload declares none."""
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())
    request = httpx.Request(
        "POST", "http://testserver/upload", files={"file": ("manual.pdf", pdf_bytes)}
    )
    body = request.read()

    with TestClient(app):  # runs the lifespan; the request below goes straight to ASGI
        raw = RawClient(body)
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/upload", "raw_path": b"/upload",
            "root_path": "", "query_string": b"", "client": ("127.0.0.1", 5000),
            "server": ("testserver", 80),
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", request.headers["content-type"].encode()),
                (b"content-length", str(len(body)).encode()),
            ],
        }
        asyncio.run(app(scope, raw.receive, raw.send))

    assert raw.status == 401
    assert raw.receive_calls == 0
    assert names(settings.inbox_dir) == []


def test_a_cross_site_form_cannot_upload(tmp_path: Path, pdf_bytes: bytes) -> None:
    """An HTML form can send multipart/form-data but cannot set X-Admin-Password."""
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app) as client:
        response = client.post(
            "/upload",
            files={"file": ("manual.pdf", pdf_bytes, "application/pdf")},
            headers={"Origin": "https://evil.example"},
        )

    assert response.status_code == 401 and names(settings.inbox_dir) == []


# --- size, content and name checks -------------------------------------------------------------


def test_declared_body_over_the_upload_limit_is_413(tmp_path: Path) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner(), max_pdf_bytes=2048)
    content = b"%PDF-" + b"0" * (2048 + 65536)

    with TestClient(app) as client:
        response = send(client, content)

    assert response.status_code == 413 and response.json() == {"detail": BODY_TOO_LARGE}
    assert names(settings.inbox_dir) == []


def test_streamed_body_over_the_upload_limit_is_413(tmp_path: Path, pdf_bytes: bytes) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner(), max_pdf_bytes=2048)
    request = httpx.Request(
        "POST", "http://testserver/upload",
        files={"file": ("manual.pdf", b"%PDF-" + b"0" * 80_000)},
    )
    body = request.read()

    def chunks() -> Iterator[bytes]:
        for start in range(0, len(body), 8192):
            yield body[start:start + 8192]

    with TestClient(app) as client:
        response = client.post(
            "/upload",
            content=chunks(),
            headers={
                "content-type": request.headers["content-type"],
                "X-Admin-Password": PASSWORD,
            },
        )

    assert "content-length" not in {k.lower() for k in response.request.headers}
    assert response.status_code == 413 and response.json() == {"detail": BODY_TOO_LARGE}
    assert names(settings.inbox_dir) == []


def test_file_over_the_pdf_limit_inside_the_body_limit_is_413(tmp_path: Path) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner(), max_pdf_bytes=2048)
    content = b"%PDF-" + b"0" * 3000  # file > 2048, body < 2048 + 65536

    with TestClient(app) as client:
        response = send(client, content)

    assert response.status_code == 413 and response.json() == {"detail": BODY_TOO_LARGE}
    assert names(settings.inbox_dir) == []  # the .part file was removed


@pytest.mark.parametrize(
    "content", [b"hello, not a pdf", b"", b"%PDF", b"%pdf-1.7 lower case"],
    ids=["text", "empty", "4-bytes", "lowercase"],
)
def test_not_a_pdf_is_422_and_leaves_no_file(tmp_path: Path, content: bytes) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app) as client:
        response = send(client, content)

    assert response.status_code == 422
    assert response.json() == {
        "detail": [{"loc": ["body", "file"], "msg": NOT_A_PDF, "type": "value_error"}]
    }
    assert names(settings.inbox_dir) == []


@pytest.mark.parametrize(
    "name",
    [f"../{MARKER_NAME}.pdf", f"..\\{MARKER_NAME}.pdf", "CON.pdf", f"{MARKER_NAME}.txt",
     f"sub/{MARKER_NAME}.pdf", f" {MARKER_NAME}.pdf", "x" * 252 + ".pdf", "a.pdf:stream"],
    ids=["dotdot", "dotdot-bs", "CON", "txt", "folder", "space", "long", "stream"],
)
def test_bad_names_are_422_and_never_echoed(tmp_path: Path, pdf_bytes: bytes, name: str) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app) as client:
        response = send(client, pdf_bytes, name)

    assert response.status_code == 422
    (item,) = response.json()["detail"]
    assert item["loc"] == ["body", "file", "filename"] and item["type"] == "value_error"
    assert item["msg"].startswith("filename must")
    assert MARKER_NAME not in response.text and "x" * 50 not in response.text
    assert names(settings.inbox_dir) == []


@pytest.mark.parametrize(
    "sent", [f"C:\\Users\\x\\{MARKER_NAME}.pdf", f"\\\\server\\share\\{MARKER_NAME}.pdf"],
    ids=["drive", "unc"],
)
def test_ie_style_full_paths_are_reduced_to_the_name_by_the_parser(
    tmp_path: Path, pdf_bytes: bytes, sent: str
) -> None:
    """python-multipart strips old-IE full paths ("C:\\...", "\\\\server\\...") to the
    base name before the app sees them; the file lands inside the inbox only."""
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app) as client:
        response = send(client, pdf_bytes, sent)

    assert response.status_code == 202
    assert response.json()["filename"] == f"{MARKER_NAME}.pdf"
    assert names(settings.inbox_dir) == [f"{MARKER_NAME}.pdf"]
    assert names(tmp_path / "out") == []


def test_missing_file_field_is_422(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app) as client:
        response = client.post(
            "/upload", data={"other": "x"}, headers={"X-Admin-Password": PASSWORD}
        )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "file"]


def test_existing_name_is_409_and_never_overwritten(tmp_path: Path, pdf_bytes: bytes) -> None:
    runner = FakeSingleFileRunner()
    app, settings = make_app(tmp_path, runner=runner)
    (settings.inbox_dir / "Manual.PDF").write_bytes(b"%PDF-original")

    with TestClient(app) as client:
        response = send(client, pdf_bytes, "manual.pdf")  # same name, other case

    assert response.status_code == 409 and response.json() == {"detail": NAME_TAKEN}
    assert names(settings.inbox_dir) == ["Manual.PDF"]
    assert (settings.inbox_dir / "Manual.PDF").read_bytes() == b"%PDF-original"
    assert runner.calls == []


def test_active_job_saves_the_file_for_the_next_scan(tmp_path: Path, pdf_bytes: bytes) -> None:
    runner = FakeSingleFileRunner()
    app, settings = make_app(tmp_path, runner=runner)

    with TestClient(app) as client:
        active, _ = app.state.pipeline.ingest_context.store.create_job_or_get_active(JobKind.SCAN)
        response = send(client, pdf_bytes)

    assert response.status_code == 202
    assert response.json() == {
        "filename": "manual.pdf", "job_id": None, "status": None, "note": SAVED_NOTE
    }
    assert names(settings.inbox_dir) == ["manual.pdf"] and runner.calls == []


# --- duplicates through the normal ingestion ---------------------------------------------------


def test_duplicate_content_under_another_name_is_skipped_and_placed(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    app, settings = make_app(tmp_path)

    with TestClient(app) as client:
        first = client.get(f"/status/{send(client, pdf_bytes, 'a.pdf').json()['job_id']}").json()
        second = client.get(f"/status/{send(client, pdf_bytes, 'b.pdf').json()['job_id']}").json()
        documents = client.get("/documents", headers={"X-Admin-Password": PASSWORD}).json()

    assert first["summary"]["outcomes"]["done"] == 1
    assert second["status"] == "succeeded" and second["summary"]["outcomes"]["skipped"] == 1
    assert second["summary"]["files"][0]["skip_reason"] == "already ingested"
    assert names(settings.processed_dir) == ["a.pdf", "b.pdf"]
    assert len(documents["documents"]) == 1  # one doc_id


def test_same_name_again_after_ingestion_is_kept_as_a_copy(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    app, settings = make_app(tmp_path)

    with TestClient(app) as client:
        first = send(client, pdf_bytes)
        client.get(f"/status/{first.json()['job_id']}")
        again = send(client, pdf_bytes)  # the inbox no longer has manual.pdf
        job = client.get(f"/status/{again.json()['job_id']}").json()

    assert again.status_code == 202
    assert job["summary"]["outcomes"]["skipped"] == 1
    assert names(settings.processed_dir) == ["manual (1).pdf", "manual.pdf"]


# --- failure cleanup -----------------------------------------------------------------------------


def test_rename_failure_leaves_neither_part_nor_final_file(
    tmp_path: Path, pdf_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(source: Path, target: Path) -> None:
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(upload_module, "_rename_no_overwrite", broken)
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())

    with TestClient(app, raise_server_exceptions=False) as client:
        response = send(client, pdf_bytes)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert names(settings.inbox_dir) == []


class Source:
    """A file-like source that can fail after some reads."""

    def __init__(self, data: bytes, fail_after: int | None = None) -> None:
        self.data = data
        self.position = 0
        self.reads = 0
        self.fail_after = fail_after

    def read(self, size: int) -> bytes:
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise OSError("disk unplugged")
        chunk = self.data[self.position:self.position + size]
        self.position += len(chunk)
        return chunk


def test_save_upload_cleans_up_on_a_read_error(tmp_path: Path) -> None:
    source = Source(b"%PDF-" + b"1" * 10, fail_after=1)

    with pytest.raises(OSError, match="disk unplugged"):
        save_upload(source, tmp_path, "a.pdf", 10_000)  # type: ignore[arg-type]

    assert names(tmp_path) == []


def test_save_upload_rename_race_is_name_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raced(source: Path, target: Path) -> None:
        target.write_bytes(b"%PDF-other")  # appeared between the check and the rename
        raise FileExistsError(str(target))

    monkeypatch.setattr(upload_module, "_rename_no_overwrite", raced)

    with pytest.raises(NameTakenError):
        save_upload(Source(b"%PDF-1"), tmp_path, "a.pdf", 10_000)  # type: ignore[arg-type]

    assert names(tmp_path) == ["a.pdf"]
    assert (tmp_path / "a.pdf").read_bytes() == b"%PDF-other"


def test_save_upload_limits_are_exact(tmp_path: Path) -> None:
    exact_source = Source(b"%PDF-" + b"1" * 95)
    exact = save_upload(exact_source, tmp_path, "a.pdf", 100)  # type: ignore[arg-type]

    with pytest.raises(UploadTooLargeError):
        save_upload(Source(b"%PDF-" + b"1" * 96), tmp_path, "b.pdf", 100)  # type: ignore[arg-type]
    with pytest.raises(NotAPdfError):
        save_upload(Source(b"PDF-1"), tmp_path, "c.pdf", 100)  # type: ignore[arg-type]

    assert exact.stat().st_size == 100
    assert names(tmp_path) == ["a.pdf"]


# --- secrets ------------------------------------------------------------------------------------


def test_password_never_in_logs_or_bodies(
    tmp_path: Path, pdf_bytes: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    app, _ = make_app(tmp_path, clock=FakeClock())

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            responses = [send(client, pdf_bytes, password=WRONG)]
            ok = send(client, pdf_bytes)
            responses += [ok, client.get(f"/status/{ok.json()['job_id']}")]
            responses += [send(client, b"not a pdf", "x.pdf"), send(client, pdf_bytes, "../a.pdf")]

    for text in [caplog.text] + [r.text + json.dumps(dict(r.headers)) for r in responses]:
        assert PASSWORD not in text and WRONG not in text


# --- stale *.part cleanup ------------------------------------------------------------------------


def test_remove_stale_part_files_touches_only_old_part_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = 1_000_000.0
    old, new = now - 3601, now - 3599
    files = {
        "old.part": old, "OLD2.PART": old, "new.part": new, "old.pdf": old,
        "old.part.pdf": old, "notes.txt": old,
    }
    for name, mtime in files.items():
        (tmp_path / name).write_bytes(b"x")
        os.utime(tmp_path / name, (mtime, mtime))
    (tmp_path / "folder.part").mkdir()
    os.utime(tmp_path / "folder.part", (old, old))

    with caplog.at_level(logging.WARNING, logger="rag_pipeline.api.upload"):
        removed = remove_stale_part_files(tmp_path, now=lambda: now)

    assert removed == 2
    assert names(tmp_path) == sorted(
        ["new.part", "old.pdf", "old.part.pdf", "notes.txt", "folder.part"]
    )
    assert "Removed 2 stale upload file(s)" in caplog.text


def test_missing_inbox_is_not_an_error(tmp_path: Path) -> None:
    assert remove_stale_part_files(tmp_path / "missing") == 0


def test_startup_removes_stale_part_files_but_never_pdfs(tmp_path: Path) -> None:
    app, settings = make_app(tmp_path, runner=FakeSingleFileRunner())
    two_hours_ago = time.time() - 7200
    for name in ("crashed.part", "waiting.pdf"):
        (settings.inbox_dir / name).write_bytes(b"%PDF-")
        os.utime(settings.inbox_dir / name, (two_hours_ago, two_hours_ago))

    with TestClient(app):
        pass

    assert names(settings.inbox_dir) == ["waiting.pdf"]
