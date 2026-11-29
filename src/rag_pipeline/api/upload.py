"""``POST /upload`` (admin only): save one PDF into the inbox, then ingest it.

Order, so nothing is read or written for a refused request:

1. Middleware: bad ``Host`` -> 400; body over ``RAG_MAX_PDF_BYTES`` + 64 KiB
   multipart overhead (the ``/upload`` path limit) -> 413.
2. :func:`rag_pipeline.api.admin.require_admin` (503 / 429 / 401). The route
   declares NO body parameter: FastAPI reads declared body/form parameters
   BEFORE dependencies, so the multipart body is parsed only after the
   password check passed (``request.form()`` in the handler).
3. Multipart field ``file``; its original file name must pass the same rules
   as ``POST /ingest`` (:func:`check_filename_format`: plain name, ``.pdf``,
   no reserved device name); errors are fixed 422 texts, never the name.
4. :func:`save_upload`: ``<inbox>/<uuid4>.part`` (not ``*.pdf``, so a scan
   never sees it), first 5 bytes must be ``%PDF-`` (else 422 ``File is not a
   PDF``), bytes counted (over ``RAG_MAX_PDF_BYTES`` -> 413), name already
   in the inbox -> 409; never overwritten. Then a no-overwrite rename to the
   final name in the same folder, so the final name never exists half
   written. On ANY failure the ``.part`` file is removed.
5. The existing single-file ingest job (as ``POST /ingest``). If another job
   is active the file stays in the inbox for the next scan: 202 with
   ``job_id`` null and a fixed note.

:func:`remove_stale_part_files` runs at startup: ``*.part`` files in the inbox
older than one hour (left by a crash) are deleted. It is the only deletion in
the project and never touches any other file.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from fastapi import BackgroundTasks, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from rag_pipeline.api.admin import require_admin
from rag_pipeline.api.jobs import run_ingest_job
from rag_pipeline.api.limits import BODY_TOO_LARGE
from rag_pipeline.api.validation import InboxFilenameError, check_filename_format
from rag_pipeline.inbox_ingestion import _rename_no_overwrite
from rag_pipeline.status_db import JobKind, JobStatus

logger = logging.getLogger(__name__)

UPLOAD_PATH = "/upload"
#: Room for the multipart boundaries and part headers on top of the PDF itself.
MULTIPART_OVERHEAD_BYTES = 65_536
FORM_FIELD = "file"
PART_SUFFIX = ".part"
PDF_MAGIC = b"%PDF-"
COPY_CHUNK_BYTES = 1_048_576
STALE_PART_SECONDS = 3600.0

NOT_A_PDF = "File is not a PDF"
FILE_REQUIRED = "A PDF file is required in the form field 'file'"
NAME_TAKEN = "A file with this name is already in the inbox"
SAVED_NOTE = "Saved; it will be ingested by the next scan"


class UploadTooLargeError(Exception):
    """The uploaded file has more bytes than allowed."""


class NotAPdfError(Exception):
    """The uploaded file does not start with ``%PDF-``."""


class NameTakenError(Exception):
    """A file with the upload's name is already in the inbox."""


class UploadResponse(BaseModel):
    """``POST /upload`` (HTTP 202): the saved file and its ingest job, if one started."""

    filename: str
    job_id: str | None
    status: JobStatus | None
    note: str | None


def upload_body_limit(max_pdf_bytes: int) -> int:
    """The body size limit for ``/upload``: the PDF limit plus multipart overhead."""
    return max_pdf_bytes + MULTIPART_OVERHEAD_BYTES


def save_upload(source: BinaryIO, inbox_dir: Path, name: str, max_bytes: int) -> Path:
    """Copy ``source`` to ``inbox_dir/name`` via a ``.part`` file; see the module docs.

    Raises:
        NameTakenError: ``name`` already exists in the inbox (nothing written).
        NotAPdfError: the content does not start with ``%PDF-``.
        UploadTooLargeError: more than ``max_bytes`` bytes.
        OSError: the folder cannot be written.
    In every error case no ``.part`` file and no final file is left behind.
    """
    final = inbox_dir / name
    if final.exists():
        raise NameTakenError(name)
    part = inbox_dir / f"{uuid.uuid4().hex}{PART_SUFFIX}"
    try:
        size = 0
        with part.open("xb") as out:
            head = source.read(len(PDF_MAGIC))
            if head != PDF_MAGIC:
                raise NotAPdfError()
            out.write(head)
            size = len(head)
            while chunk := source.read(COPY_CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLargeError()
                out.write(chunk)
        try:
            # Windows: os.rename never replaces an existing file (FileExistsError).
            _rename_no_overwrite(part, final)
        except FileExistsError as exc:
            raise NameTakenError(name) from exc
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    logger.info("Upload saved as %s (%d bytes)", final.name, size)
    return final


def remove_stale_part_files(
    inbox_dir: Path,
    *,
    max_age_seconds: float = STALE_PART_SECONDS,
    now: Callable[[], float] = time.time,
) -> int:
    """Delete ``*.part`` files in ``inbox_dir`` older than ``max_age_seconds``; return count.

    Only regular files whose suffix is exactly ``.part`` (any case) are
    touched; a problem with one file is a WARNING and never raises.
    """
    if not inbox_dir.is_dir():
        return 0
    try:
        entries = list(inbox_dir.iterdir())
    except OSError as exc:
        logger.warning("Could not list the inbox for stale upload files: %s", exc)
        return 0
    cutoff = now() - max_age_seconds
    removed = 0
    for entry in entries:
        if entry.suffix.lower() != PART_SUFFIX or not entry.is_file():
            continue
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            entry.unlink()
        except OSError as exc:
            logger.warning("Could not remove stale upload file %s: %s", entry.name, exc)
            continue
        removed += 1
    if removed:
        logger.warning("Removed %d stale upload file(s) (*.part older than 1 hour)", removed)
    return removed


def _invalid(loc: tuple[str, ...], msg: str, error_type: str) -> RequestValidationError:
    return RequestValidationError([{"loc": loc, "msg": msg, "type": error_type}])


async def upload_file(
    request: Request,
    background_tasks: BackgroundTasks,
    _admin: None = Depends(require_admin),
) -> UploadResponse:
    """Save one uploaded PDF in the inbox and start its ingest job (admin only)."""
    state = request.app.state.pipeline
    settings = state.settings
    form = await request.form(max_files=1, max_fields=1)
    try:
        upload = form.get(FORM_FIELD)
        if not isinstance(upload, UploadFile):
            raise _invalid(("body", FORM_FIELD), FILE_REQUIRED, "missing")
        name = upload.filename or ""
        try:
            check_filename_format(name)
        except InboxFilenameError as exc:
            # str(exc) is one of validation.py's fixed messages (never the name).
            raise _invalid(("body", FORM_FIELD, "filename"), str(exc), "value_error") from exc
        try:
            saved = await run_in_threadpool(
                save_upload, upload.file, settings.inbox_dir, name, settings.max_pdf_bytes
            )
        except NotAPdfError as exc:
            raise _invalid(("body", FORM_FIELD), NOT_A_PDF, "value_error") from exc
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=BODY_TOO_LARGE) from exc
        except NameTakenError as exc:
            raise HTTPException(status_code=409, detail=NAME_TAKEN) from exc
    finally:
        await form.close()

    context = state.ingest_context
    job, created = await run_in_threadpool(
        context.store.create_job_or_get_active, JobKind.INGEST, saved.name
    )
    if not created:
        logger.info(
            "Upload %s saved; job %s is active, left for the next scan", saved.name, job.job_id
        )
        return UploadResponse(filename=saved.name, job_id=None, status=None, note=SAVED_NOTE)
    background_tasks.add_task(
        run_ingest_job, job.job_id, context, settings, state.single_file_runner, saved.name
    )
    return UploadResponse(filename=saved.name, job_id=job.job_id, status=job.status, note=None)
