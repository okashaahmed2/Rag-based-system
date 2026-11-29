"""Phase 12 Step B1: PDF size/page limits and path-free document errors.

Real tiny PDFs (pymupdf), tmp_path SQLite + Chroma, stub embedding model.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from pydantic import ValidationError

from rag_pipeline.config import Settings
from rag_pipeline.extraction import (
    PdfExtractionError,
    PdfTooLargeError,
    PdfTooManyPagesError,
    extract_pdf,
)
from rag_pipeline.inbox_ingestion import ingest_inbox
from rag_pipeline.ingestion import (
    IngestContext,
    IngestOutcome,
    build_ingest_context,
    ingest_document,
)
from rag_pipeline.path_redaction import path_variants, replace_paths
from rag_pipeline.preparation import prepare_document
from rag_pipeline.status_db import DocumentStatus, StatusStore
from rag_pipeline.vector_store import open_collection
from tests.test_ingestion import DIM, MODEL_NAME, StubModel, body, write_pdf

CHUNKS = {"chunk_size": 200, "chunk_overlap": 40}


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_context(tmp_path: Path, **limits: Any) -> IngestContext:
    store = StatusStore(tmp_path / "state" / "status.db")
    store.initialize()
    return IngestContext(
        store=store,
        collection=open_collection(tmp_path / "chroma", "chunks", MODEL_NAME, DIM),
        model=StubModel(),
        embedding_model_name=MODEL_NAME,
        embedding_batch_size=4,
        max_ingest_attempts=3,
        **CHUNKS,
        **limits,
    )


class CallSpy:
    """Records calls to a patched method and delegates (or fails when ``forbid``)."""

    def __init__(self, target: Any, forbid: bool = False) -> None:
        self.target = target
        self.forbid = forbid
        self.calls = 0

    def __get__(self, instance: Any, owner: Any) -> Any:  # behave like a method
        def bound(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.forbid:
                raise AssertionError("must not be called")
            return self.target(instance, *args, **kwargs)

        return bound


@pytest.fixture
def read_bytes_spy(monkeypatch: pytest.MonkeyPatch) -> CallSpy:
    spy = CallSpy(Path.read_bytes)
    monkeypatch.setattr(Path, "read_bytes", spy)
    return spy


@pytest.fixture
def get_text_spy(monkeypatch: pytest.MonkeyPatch) -> CallSpy:
    spy = CallSpy(pymupdf.Page.get_text)
    monkeypatch.setattr(pymupdf.Page, "get_text", spy)
    return spy


def assert_path_free(message: str, path: Path) -> None:
    assert ":\\" not in message
    assert str(path.parent) not in message and str(path.resolve().parent) not in message


# --- extraction: size limit -----------------------------------------------------------


def test_size_exactly_at_the_limit_is_extracted(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "a.pdf", [body(1)])
    size = pdf.stat().st_size

    document = extract_pdf(pdf, max_bytes=size)

    assert document.page_count == 1


def test_size_one_over_the_limit_is_refused_without_reading(
    tmp_path: Path, read_bytes_spy: CallSpy, get_text_spy: CallSpy
) -> None:
    pdf = write_pdf(tmp_path / "big.pdf", [body(1)])
    size = pdf.stat().st_size
    read_bytes_spy.calls = 0

    with pytest.raises(PdfTooLargeError) as caught:
        extract_pdf(pdf, max_bytes=size - 1)

    assert str(caught.value) == f"file size {size} bytes exceeds the limit of {size - 1} bytes"
    assert read_bytes_spy.calls == 0 and get_text_spy.calls == 0
    assert "big.pdf" not in str(caught.value)
    assert_path_free(str(caught.value), pdf)


def test_size_check_of_a_missing_file_is_a_normal_extraction_error(tmp_path: Path) -> None:
    with pytest.raises(PdfExtractionError) as caught:
        extract_pdf(tmp_path / "missing.pdf", max_bytes=10_000)

    assert not isinstance(caught.value, PdfTooLargeError)


# --- extraction: page limit -----------------------------------------------------------


def test_pages_exactly_at_the_limit_are_extracted(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "three.pdf", [body(1), body(2), body(3)])

    assert extract_pdf(pdf, max_pages=3).page_count == 3


def test_one_page_over_the_limit_extracts_no_page_text(
    tmp_path: Path, get_text_spy: CallSpy
) -> None:
    pdf = write_pdf(tmp_path / "four.pdf", [body(1), body(2), body(3), body(4)])
    get_text_spy.forbid = True

    with pytest.raises(PdfTooManyPagesError) as caught:
        extract_pdf(pdf, max_pages=3)

    assert str(caught.value) == "4 pages exceeds the limit of 3"
    assert get_text_spy.calls == 0
    assert "four.pdf" not in str(caught.value)
    assert_path_free(str(caught.value), pdf)


def test_limit_errors_are_extraction_errors() -> None:
    assert issubclass(PdfTooLargeError, PdfExtractionError)
    assert issubclass(PdfTooManyPagesError, PdfExtractionError)


def test_no_limits_keep_the_old_behaviour(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "a.pdf", [body(1), body(2)])

    assert extract_pdf(pdf) == extract_pdf(pdf, max_bytes=None, max_pages=None)


# --- normal PDFs are unaffected ---------------------------------------------------------


def test_prepared_chunks_are_identical_with_and_without_limits(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "lecture.pdf", [body(1), body(2), body(3)])

    plain = prepare_document(pdf, **CHUNKS)
    limited = prepare_document(pdf, **CHUNKS, max_pdf_bytes=52_428_800, max_pdf_pages=500)

    assert limited == plain
    assert [c.chunk_id for c in limited.chunks] == [c.chunk_id for c in plain.chunks]


def test_ingested_chunks_are_identical_with_default_limits(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "pdfs" / "lecture.pdf", [body(1), body(2), body(3)])
    defaults = Settings(_env_file=None)
    expected = prepare_document(pdf, **CHUNKS)

    without = make_context(tmp_path / "a")
    with_limits = make_context(
        tmp_path / "b", max_pdf_bytes=defaults.max_pdf_bytes, max_pdf_pages=defaults.max_pdf_pages
    )
    results = [ingest_document(pdf, context) for context in (without, with_limits)]

    ids = [
        sorted(c.collection.get(where={"doc_id": r.doc_id}, include=[])["ids"])
        for c, r in zip((without, with_limits), results)
    ]
    assert [r.outcome for r in results] == [IngestOutcome.DONE, IngestOutcome.DONE]
    assert results[0].chunk_count == results[1].chunk_count == len(expected.chunks)
    assert ids[0] == ids[1] == sorted(c.chunk_id for c in expected.chunks)


# --- ingestion: failed status with a fixed, path-free message -------------------------


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_pdf_pages": 2}, "PdfTooManyPagesError: 3 pages exceeds the limit of 2"),
        (
            {"max_pdf_bytes": 1},
            "PdfTooLargeError: file size {size} bytes exceeds the limit of 1 bytes",
        ),
    ],
    ids=["pages", "bytes"],
)
def test_over_limit_document_fails_with_a_fixed_message(
    tmp_path: Path, limits: dict[str, int], expected: str
) -> None:
    pdf = write_pdf(tmp_path / "inbox" / "report.pdf", [body(1), body(2), body(3)])
    context = make_context(tmp_path, **limits)

    result = ingest_document(pdf, context)

    record = context.store.get_document(result.doc_id or "")
    assert result.outcome is IngestOutcome.FAILED
    assert record is not None and record.status is DocumentStatus.FAILED
    assert record.attempts == 1
    assert record.error_message == expected.format(size=pdf.stat().st_size)
    assert "report.pdf" not in record.error_message and str(tmp_path) not in record.error_message
    assert_path_free(record.error_message, pdf)


def test_other_document_errors_are_stored_without_paths(tmp_path: Path) -> None:
    pdf = tmp_path / "inbox" / "broken.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"this is not a pdf")
    context = make_context(tmp_path)

    result = ingest_document(pdf, context)

    record = context.store.get_document(result.doc_id or "")
    assert record is not None and record.error_message is not None
    assert record.error_message.startswith("PdfExtractionError: Invalid or empty PDF broken.pdf")
    assert str(tmp_path) not in record.error_message
    assert_path_free(record.error_message, pdf)
    assert result.error_message == record.error_message


def test_full_detail_stays_in_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pdf = write_pdf(tmp_path / "inbox" / "report.pdf", [body(1), body(2), body(3)])

    with caplog.at_level("ERROR"):
        ingest_document(pdf, make_context(tmp_path, max_pdf_pages=2))

    assert str(pdf) in caplog.text


def test_retries_cost_no_text_and_end_in_failed_folder(
    tmp_path: Path, get_text_spy: CallSpy
) -> None:
    dirs = {name: tmp_path / name for name in ("inbox", "processed", "failed", "needs_ocr")}
    write_pdf(dirs["inbox"] / "long.pdf", [body(1), body(2), body(3)])
    context = make_context(tmp_path, max_pdf_pages=2)
    get_text_spy.forbid = True

    placements = []
    for _ in range(3):
        ingest_inbox(context, dirs["inbox"], dirs["processed"], dirs["failed"], dirs["needs_ocr"])
        placements.append(
            (sorted(p.name for p in dirs["inbox"].iterdir()),
             sorted(p.name for p in dirs["failed"].iterdir()) if dirs["failed"].exists() else [])
        )
    fourth = ingest_inbox(
        context, dirs["inbox"], dirs["processed"], dirs["failed"], dirs["needs_ocr"]
    )

    assert placements == [(["long.pdf"], []), (["long.pdf"], []), ([], ["long.pdf"])]
    assert get_text_spy.calls == 0
    (record,) = context.store.list_documents()
    assert (record.status, record.attempts) == (DocumentStatus.FAILED, 3)
    assert record.error_message == "PdfTooManyPagesError: 3 pages exceeds the limit of 2"
    assert fourth.ingest_results == ()  # nothing left in the inbox


def test_existing_rows_are_not_rewritten(tmp_path: Path) -> None:
    """Old rows with a path in error_message stay as they are (no migration)."""
    context = make_context(tmp_path)
    old = "PdfExtractionError: Invalid or empty PDF C:\\old\\inbox\\x.pdf: broken"
    context.store.register_document("d" * 64, "x.pdf")
    context.store.mark_processing("d" * 64)
    context.store.mark_failed("d" * 64, old)

    build = make_context(tmp_path)  # a new context on the same database

    with sqlite3.connect(build.store.path) as conn:
        (stored,) = conn.execute("SELECT error_message FROM documents").fetchone()
    assert stored == old


# --- context and settings ---------------------------------------------------------------


def test_build_ingest_context_takes_the_limits_from_settings(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        chroma_path=tmp_path / "chroma",
        status_db_path=tmp_path / "state" / "status.db",
        embedding_model_name=MODEL_NAME,
        max_pdf_bytes=4096,
        max_pdf_pages=7,
    )

    context = build_ingest_context(settings, model_loader=lambda name, local: StubModel())

    assert (context.max_pdf_bytes, context.max_pdf_pages) == (4096, 7)


@pytest.mark.parametrize("field", ["max_pdf_bytes", "max_pdf_pages"])
@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_invalid_context_limits_are_refused(tmp_path: Path, field: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=field):
        make_context(tmp_path, **{field: bad})


def test_pdf_limit_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.max_pdf_bytes == 52_428_800
    assert settings.max_pdf_pages == 500


def test_pdf_limit_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_MAX_PDF_BYTES", "1024")
    monkeypatch.setenv("RAG_MAX_PDF_PAGES", "1")

    settings = Settings(_env_file=None)

    assert (settings.max_pdf_bytes, settings.max_pdf_pages) == (1024, 1)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("RAG_MAX_PDF_BYTES", "1023", "RAG_MAX_PDF_BYTES must be >= 1024"),
        ("RAG_MAX_PDF_PAGES", "0", "RAG_MAX_PDF_PAGES must be >= 1"),
    ],
)
def test_too_small_pdf_limits_raise(
    name: str, value: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)


# --- path_redaction (moved from api/jobs.py) ------------------------------------------


def test_replace_paths_replaces_full_resolved_and_parent_spellings(tmp_path: Path) -> None:
    path = tmp_path / "inbox" / "a.pdf"
    text = f"open {path} failed; resolved {path.resolve()}; in {path.parent}"

    assert replace_paths(text, path) == "open a.pdf failed; resolved a.pdf; in a.pdf"
    assert path_variants(path) == sorted(path_variants(path), key=len, reverse=True)


def test_replace_paths_keeps_relative_parents(tmp_path: Path) -> None:
    assert "inbox" not in path_variants(Path("inbox") / "a.pdf")
