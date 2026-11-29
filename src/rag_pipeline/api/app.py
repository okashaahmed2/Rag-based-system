"""FastAPI app factory: lifespan wiring, ``GET /health``, scan and ingest jobs.

Routes: ``GET /health``, ``POST /ingest/scan`` (202, starts a background scan
job or returns the active one), ``POST /ingest`` (202, ingests one file that
is already in the inbox; 409 while any job is active),
``GET /status/{job_id}`` and ``POST /query`` (200, answer with citations;
502/503/504 when retrieval or the LLM fails). The static web UI
(``RAG_WEB_DIR``) is mounted at ``/ui`` after every API route, and ``GET /``
redirects there (307); a missing UI folder stops :func:`create_app`
(:class:`WebUiDirError`).

Run with::

    .venv\\Scripts\\python.exe -m uvicorn rag_pipeline.api.app:create_app --factory --host 127.0.0.1 --port 8000

No app object exists at import time: importing this module loads no model and
opens no store. :func:`create_app` only builds the FastAPI object; the real
work happens in its lifespan, once per server start:

1. :func:`rag_pipeline.ingestion.build_ingest_context` runs EXACTLY ONCE (it
   initializes the status store, recovers interrupted documents, loads the
   embedding model and opens the collection). It must never run per request:
   recovery would mark an in-flight document ``failed``.
   Then jobs left ``queued``/``running`` by an earlier process are marked
   ``failed`` (:meth:`StatusStore.recover_interrupted_jobs`), also exactly
   once and before any request is accepted.
2. The :class:`RetrievalContext` reuses that context's store, collection and
   model, so the process holds one Chroma client and one model.
3. One ``httpx.Client`` for Ollama is shared by all requests and closed on
   shutdown.

A failing setup (:class:`IngestionSetupError`) is logged and re-raised, so the
server never starts half-working.

Route functions are plain ``def`` (not ``async def``): the pipeline calls are
blocking, and FastAPI runs ``def`` routes in its worker threadpool.

Response bodies never contain an absolute path, an OS or httpx error text, a
URL, a traceback or a submitted value (logs may keep full detail):

* any unhandled exception -> 500 ``{"detail": "Internal server error"}``,
  traceback logged once by :func:`handle_unexpected_error`;
* every 422 -> ``{"detail": [{"loc", "msg", "type"}]}`` (no ``input``,
  ``ctx`` or ``url``), also for a bad ``/ingest`` file name;
* ``/health`` ``ollama.error`` is a fixed code (``unavailable``, ``timeout``,
  ``model_not_found``, ``bad_response``);
* a body over ``RAG_API_MAX_BODY_BYTES`` -> 413, a bad ``Content-Length`` ->
  400 (:mod:`rag_pipeline.api.limits`); a ``Host`` not in
  ``RAG_API_ALLOWED_HOSTS`` -> 400; ``/docs``, ``/redoc`` and
  ``/openapi.json`` exist only with ``RAG_API_DOCS_ENABLED=true``.
"""

from __future__ import annotations

import enum
import functools
import logging
import mimetypes
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from rag_pipeline.answering import AnswerStatus, RagAnswer, answer_question

from rag_pipeline.api.admin import Clock as AdminClock
from rag_pipeline.api.admin import build_admin_guard
from rag_pipeline.api.documents import DocumentsResponse, list_documents
from rag_pipeline.api.exposure import ExposureGateMiddleware, is_remote
from rag_pipeline.api.query_limits import (
    BUSY,
    BUSY_RETRY_AFTER_SECONDS,
    ConcurrencyLimit,
    SlidingWindowLimit,
)
from rag_pipeline.api.jobs import (
    InboxRunner,
    SingleFileRunner,
    prune_old_jobs,
    run_ingest_job,
    run_job,
)
from rag_pipeline.api.limits import BodySizeLimitMiddleware
from rag_pipeline.api.upload import (
    UPLOAD_PATH,
    UploadResponse,
    remove_stale_part_files,
    upload_body_limit,
    upload_file,
)
from rag_pipeline.api.validation import (
    FILE_NOT_FOUND,
    MAX_FILENAME_CHARS,
    InboxFilenameError,
    InboxFileNotFoundError,
    validate_inbox_filename,
)
from rag_pipeline.config import MAX_QUERY_TOP_K, MIN_QUERY_TOP_K, Settings, get_settings
from rag_pipeline.embeddings import load_embedding_model
from rag_pipeline.inbox_ingestion import ingest_inbox, ingest_one_file
from rag_pipeline.ingestion import (
    IngestContext,
    IngestionSetupError,
    ModelLoader,
    build_ingest_context,
)
from rag_pipeline.llm import (
    LLMError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    chat,
    check_ollama,
)
from rag_pipeline.logging_config import setup_logging
from rag_pipeline.retrieval import RetrievalContext, RetrievalError
from rag_pipeline.smalltalk import REPLIES, classify_smalltalk, strip_leading_greeting
from rag_pipeline.status_db import (
    DocumentStatus,
    JobKind,
    JobRecord,
    JobStatus,
    StatusStoreError,
)

logger = logging.getLogger(__name__)

API_TITLE = "RAG Document Pipeline API"
API_VERSION = "0.1.0"

#: ``http_client_factory(settings)`` builds the shared Ollama client (tests inject one).
HttpClientFactory = Callable[[Settings], httpx.Client]

#: Job ids made by the store (``uuid4().hex``); anything else is 404 without a lookup.
JOB_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
JOB_NOT_FOUND = "job not found"
JOB_CONFLICT = "another job is active; retry when it has finished"

#: Longest accepted question, after stripping.
MAX_QUESTION_CHARS = 1000

#: Body of every unhandled-exception response (HTTP 500).
INTERNAL_ERROR = "Internal server error"

#: Where the static web UI (``RAG_WEB_DIR``) is mounted; ``GET /`` redirects here.
UI_PATH = "/ui"


class WebUiDirError(RuntimeError):
    """``RAG_WEB_DIR`` is not an existing folder; the server does not start."""

#: Timeout of each ``/health`` request to Ollama (connect, read, write, pool), in
#: seconds; deliberately NOT ``RAG_LLM_TIMEOUT_SECONDS`` (the answer timeout).
HEALTH_CHECK_TIMEOUT_SECONDS = 5.0

#: ``/health`` ``ollama.error`` codes (never an exception text, URL or OS error).
OllamaErrorCode = Literal["unavailable", "timeout", "model_not_found", "bad_response"]

#: ``POST /query`` error mapping: exception type -> (HTTP status, fixed detail).
#: Checked in order; anything else is re-raised (HTTP 500, fixed body). The detail never
#: contains the question, a URL or a local path.
QUERY_ERRORS: tuple[tuple[type[Exception], int, str], ...] = (
    (RetrievalError, 503, "retrieval unavailable"),
    (LLMUnavailableError, 503, "LLM server unavailable"),
    (LLMModelNotFoundError, 503, "LLM model not available"),
    (LLMResponseError, 502, "invalid response from LLM server"),
    (LLMTimeoutError, 504, "LLM timed out"),
)


@dataclass(frozen=True)
class ApiState:
    """Everything the routes need, built once by the lifespan (``app.state.pipeline``)."""

    settings: Settings
    ingest_context: IngestContext
    retrieval_context: RetrievalContext
    http_client: httpx.Client
    inbox_runner: InboxRunner
    single_file_runner: SingleFileRunner


# --- response models -------------------------------------------------------------


class CollectionHealth(BaseModel):
    """The Chroma collection holding the chunks."""

    name: str
    chunk_count: int


class OllamaHealth(BaseModel):
    """Whether answers can be generated right now."""

    reachable: bool
    model: str
    model_available: bool
    #: Fixed code when the check failed; details are only in the log.
    error: OllamaErrorCode | None


class DocumentCounts(BaseModel):
    """Number of documents per status (every status present, 0 if none)."""

    pending: int
    processing: int
    done: int
    failed: int
    needs_ocr: int


class ActiveJob(BaseModel):
    """The job that is ``queued`` or ``running`` right now."""

    job_id: str
    kind: JobKind
    status: JobStatus


class HealthResponse(BaseModel):
    """``GET /health``: ``degraded`` when Ollama is down or the model is missing."""

    status: Literal["ok", "degraded"]
    embedding_model: str
    collection: CollectionHealth
    documents: DocumentCounts
    active_job: ActiveJob | None
    ollama: OllamaHealth


class ScanResponse(BaseModel):
    """``POST /ingest/scan`` (HTTP 202): the new job, or the job already active."""

    job_id: str
    kind: JobKind
    status: JobStatus
    already_running: bool


class IngestRequest(BaseModel):
    """``POST /ingest`` body: the name of a PDF already in the inbox (no folders)."""

    filename: Annotated[str, Field(max_length=MAX_FILENAME_CHARS)]


class IngestResponse(BaseModel):
    """``POST /ingest`` (HTTP 202): the new single-file ingest job."""

    job_id: str
    kind: JobKind
    target: str
    status: JobStatus
    already_running: bool


class ConflictingJob(BaseModel):
    """The active job that blocks a new ``POST /ingest``."""

    job_id: str
    kind: JobKind
    status: JobStatus
    target: str | None


class IngestConflictResponse(BaseModel):
    """``POST /ingest`` (HTTP 409): a job is active, nothing was started."""

    detail: str
    active_job: ConflictingJob


class QueryRequest(BaseModel):
    """``POST /query`` body. ``question`` is stripped, then must be 1..1000 characters."""

    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS),
    ]
    #: ``None`` uses ``RAG_QUERY_TOP_K``; a strict int (no bool, no string).
    top_k: Annotated[int, Field(strict=True, ge=MIN_QUERY_TOP_K, le=MAX_QUERY_TOP_K)] | None = (
        None
    )


class QueryCitation(BaseModel):
    """A source the answer cites (``[S<n>]``)."""

    source_number: int
    doc_id: str
    filename: str
    page_number: int


class QuerySource(BaseModel):
    """A retrieved source sent to the LLM (no chunk text)."""

    source_number: int
    doc_id: str
    filename: str
    page_number: int
    similarity: float


class QueryTimings(BaseModel):
    """LLM timings in seconds; ``None`` when the LLM was not called."""

    total_seconds: float | None
    load_seconds: float | None
    prompt_eval_seconds: float | None
    eval_seconds: float | None


class QueryStatus(str, enum.Enum):
    """``POST /query`` status: every :class:`AnswerStatus` value plus ``smalltalk``."""

    ANSWERED = AnswerStatus.ANSWERED.value
    NOT_FOUND = AnswerStatus.NOT_FOUND.value
    NO_CITATIONS = AnswerStatus.NO_CITATIONS.value
    BAD_CITATIONS = AnswerStatus.BAD_CITATIONS.value
    EMPTY = AnswerStatus.EMPTY.value
    #: The message was only small talk: fixed reply, no retrieval, no LLM.
    SMALLTALK = "smalltalk"


class QueryResponse(BaseModel):
    """``POST /query`` (HTTP 200).

    ``answer`` fails closed: the model text only when ``status`` is
    ``answered``, the fixed not-found message for ``not_found``, the fixed
    reply for ``smalltalk``, otherwise ``null``. ``citations`` is empty
    unless ``status`` is ``answered``.
    """

    status: QueryStatus
    answer: str | None
    citations: list[QueryCitation]
    sources: list[QuerySource]
    llm_called: bool
    top_k: int
    truncated: bool
    thinking_leaked: bool
    timings: QueryTimings

    @classmethod
    def from_answer(cls, result: RagAnswer) -> QueryResponse:
        answered = result.status is AnswerStatus.ANSWERED
        if answered or result.status is AnswerStatus.NOT_FOUND:
            answer: str | None = result.answer_text
        else:
            answer = None
        citations = [
            QueryCitation(
                source_number=c.source_number,
                doc_id=c.doc_id,
                filename=c.filename,
                page_number=c.page_number,
            )
            for c in result.citations
        ] if answered else []
        sources = [
            QuerySource(
                source_number=s.source_number,
                doc_id=s.doc_id,
                filename=s.filename,
                page_number=s.page_number,
                similarity=s.similarity,
            )
            for s in result.sources
        ]
        called = result.llm_called
        timings = QueryTimings(
            total_seconds=result.total_seconds if called else None,
            load_seconds=result.load_seconds if called else None,
            prompt_eval_seconds=result.prompt_eval_seconds if called else None,
            eval_seconds=result.eval_seconds if called else None,
        )
        return cls(
            status=QueryStatus(result.status.value),
            answer=answer,
            citations=citations,
            sources=sources,
            llm_called=called,
            top_k=result.top_k,
            truncated=result.truncated,
            thinking_leaked=result.thinking_leaked,
            timings=timings,
        )

    @classmethod
    def smalltalk(cls, reply: str, top_k: int, total_seconds: float) -> QueryResponse:
        """The fixed small-talk reply: nothing retrieved, LLM not called."""
        return cls(
            status=QueryStatus.SMALLTALK,
            answer=reply,
            citations=[],
            sources=[],
            llm_called=False,
            top_k=top_k,
            truncated=False,
            thinking_leaked=False,
            timings=QueryTimings(
                total_seconds=total_seconds,
                load_seconds=None,
                prompt_eval_seconds=None,
                eval_seconds=None,
            ),
        )


class JobResponse(BaseModel):
    """``GET /status/{job_id}``: one job; ``summary`` is set once it finished."""

    job_id: str
    kind: JobKind
    target: str | None
    status: JobStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error_message: str | None
    summary: dict[str, Any] | None

    @classmethod
    def from_record(cls, job: JobRecord) -> JobResponse:
        return cls(
            job_id=job.job_id,
            kind=job.kind,
            target=job.target,
            status=job.status,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            error_message=job.error_message,
            summary=job.summary,
        )


class ErrorResponse(BaseModel):
    """Body of an error response."""

    detail: str


class ValidationErrorItem(BaseModel):
    """One problem with the request; never contains the submitted value."""

    loc: list[str | int]
    msg: str
    type: str


class ValidationErrorResponse(BaseModel):
    """Body of every HTTP 422 response (Pydantic errors and bad file names alike)."""

    detail: list[ValidationErrorItem]


# --- helpers -----------------------------------------------------------------------


def default_http_client(settings: Settings) -> httpx.Client:
    """The shared Ollama client with the configured timeout."""
    return httpx.Client(timeout=settings.llm_timeout_seconds)


def retrieval_context_from(ingest_context: IngestContext) -> RetrievalContext:
    """A retrieval context sharing the ingest context's store, collection and model."""
    return RetrievalContext(
        store=ingest_context.store,
        collection=ingest_context.collection,
        model=ingest_context.model,
    )


def get_api_state(request: Request) -> ApiState:
    """The :class:`ApiState` stored by the lifespan."""
    state: ApiState = request.app.state.pipeline
    return state


#: ``/health`` mapping: LLM error type -> (reachable, fixed code). Checked in order;
#: any other :class:`LLMError` counts as ``unavailable``.
OLLAMA_HEALTH_ERRORS: tuple[tuple[type[LLMError], bool, OllamaErrorCode], ...] = (
    (LLMModelNotFoundError, True, "model_not_found"),
    # The server answered, but not usefully: reachable, model state unknown.
    (LLMResponseError, True, "bad_response"),
    (LLMTimeoutError, False, "timeout"),
    (LLMUnavailableError, False, "unavailable"),
)


def ollama_health(settings: Settings, client: httpx.Client) -> OllamaHealth:
    """Check Ollama with the short health timeout; never raises for an Ollama problem.

    The response carries a fixed code only (:data:`OLLAMA_HEALTH_ERRORS`);
    the details (URL, OS error text) are logged by :mod:`rag_pipeline.llm`.
    """
    try:
        check_ollama(settings, client=client, timeout=HEALTH_CHECK_TIMEOUT_SECONDS)
    except LLMError as exc:
        reachable, code = False, "unavailable"
        for error_type, type_reachable, type_code in OLLAMA_HEALTH_ERRORS:
            if isinstance(exc, error_type):
                reachable, code = type_reachable, type_code
                break
        return OllamaHealth(
            reachable=reachable, model=settings.llm_model, model_available=False, error=code
        )
    return OllamaHealth(
        reachable=True, model=settings.llm_model, model_available=True, error=None
    )


def validation_error_items(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``{"loc", "msg", "type"}`` per error; ``input``, ``ctx`` and ``url`` are dropped."""
    return [
        {
            "loc": [
                part if isinstance(part, (str, int)) else str(part)
                for part in error.get("loc", ())
            ],
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        for error in errors
    ]


def handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    """HTTP 422 with the one documented shape (:class:`ValidationErrorResponse`)."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    return JSONResponse(status_code=422, content={"detail": validation_error_items(errors)})


def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """HTTP 500 with a fixed body; the traceback is logged once (no request body)."""
    logger.error(
        "Unhandled %s on %s %s",
        type(exc).__name__,
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(status_code=500, content={"detail": INTERNAL_ERROR})


def document_counts(state: ApiState) -> DocumentCounts:
    """Number of documents per status (every status present, 0 if none)."""
    counts = Counter(r.status.value for r in state.ingest_context.store.list_documents())
    values = {status.value: counts.get(status.value, 0) for status in DocumentStatus}
    return DocumentCounts(**values)


def active_job(state: ApiState) -> ActiveJob | None:
    """The active job, or ``None``."""
    job = state.ingest_context.store.get_active_job()
    if job is None:
        return None
    return ActiveJob(job_id=job.job_id, kind=job.kind, status=job.status)


# --- routes ------------------------------------------------------------------------

def health(request: Request) -> HealthResponse | JSONResponse:
    """Pipeline and Ollama status; HTTP 200 even when Ollama is down (``degraded``).

    A remote request (through a tunnel, see :mod:`rag_pipeline.api.exposure`)
    gets only ``{"status": "ok" | "degraded"}``: no model names, counts, job
    ids or Ollama details.
    """
    state = get_api_state(request)
    ollama = ollama_health(state.settings, state.http_client)
    status = "ok" if ollama.reachable and ollama.model_available else "degraded"
    if is_remote(request):
        return JSONResponse({"status": status})
    collection = state.ingest_context.collection
    return HealthResponse(
        status=status,
        embedding_model=state.ingest_context.embedding_model_name,
        collection=CollectionHealth(name=collection.name, chunk_count=collection.count()),
        documents=document_counts(state),
        active_job=active_job(state),
        ollama=ollama,
    )


def ingest_scan(request: Request, background_tasks: BackgroundTasks) -> ScanResponse:
    """Start a scan of the inbox in the background, unless a job is already active.

    Always HTTP 202. If any job (scan or ingest) is ``queued`` or ``running``,
    that job is returned with ``already_running=true`` and nothing is started.
    """
    state = get_api_state(request)
    job, created = state.ingest_context.store.create_job_or_get_active(JobKind.SCAN)
    if created:
        background_tasks.add_task(
            run_job, job.job_id, state.ingest_context, state.settings, state.inbox_runner
        )
    return ScanResponse(
        job_id=job.job_id, kind=job.kind, status=job.status, already_running=not created
    )


def ingest_file(
    body: IngestRequest, request: Request, background_tasks: BackgroundTasks
) -> IngestResponse | JSONResponse:
    """Ingest one PDF that is already in the inbox, in the background.

    The name is validated before any job is created: 422 for a bad name (the
    same list shape as every other 422, ``loc`` ``["body", "filename"]``, a
    fixed ``msg``), 404 if no such regular file is directly in the inbox. If
    any job is active, 409 with that job and nothing is started; otherwise
    202 with the new job.
    """
    state = get_api_state(request)
    try:
        path = validate_inbox_filename(body.filename, state.settings.inbox_dir)
    except InboxFilenameError as exc:
        # str(exc) is one of validation.py's fixed messages (never the name).
        raise RequestValidationError(
            [{"loc": ("body", "filename"), "msg": str(exc), "type": "value_error"}]
        ) from exc
    except InboxFileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=FILE_NOT_FOUND) from exc

    job, created = state.ingest_context.store.create_job_or_get_active(
        JobKind.INGEST, target=path.name
    )
    if not created:
        conflict = IngestConflictResponse(
            detail=JOB_CONFLICT,
            active_job=ConflictingJob(
                job_id=job.job_id, kind=job.kind, status=job.status, target=job.target
            ),
        )
        return JSONResponse(status_code=409, content=conflict.model_dump(mode="json"))
    background_tasks.add_task(
        run_ingest_job,
        job.job_id,
        state.ingest_context,
        state.settings,
        state.single_file_runner,
        path.name,
    )
    return IngestResponse(
        job_id=job.job_id,
        kind=job.kind,
        target=path.name,
        status=job.status,
        already_running=False,
    )


def query(body: QueryRequest, request: Request) -> QueryResponse:
    """Answer a question from the ``done`` documents, with citations.

    Small-talk gate first (:mod:`rag_pipeline.smalltalk`, before any
    retrieval, also with no done documents): a message that is only small
    talk gets the fixed reply of its category (``status`` ``smalltalk``, no
    retrieval, no LLM). Otherwise an opening greeting followed by ``, ! . -``
    is removed and the rest goes through the normal pipeline.

    Load limits (:mod:`rag_pipeline.api.query_limits`, after the small-talk
    gate): at most ``RAG_QUERY_MAX_CONCURRENT`` answers in flight (429
    ``Server busy, try again shortly``, ``Retry-After: 5``) and, for remote
    callers only, ``RAG_PUBLIC_QUERY_PER_MINUTE`` per 60 s (429, Retry-After =
    seconds until a slot frees).

    Uses the shared Ollama client. Known failures map to fixed messages
    (:data:`QUERY_ERRORS`); the question is never logged or echoed.
    """
    state = get_api_state(request)
    started = time.perf_counter()
    category = classify_smalltalk(body.question)
    if category is not None:
        logger.info("Query: smalltalk category=%s", category)
        top_k = body.top_k if body.top_k is not None else state.settings.query_top_k
        return QueryResponse.smalltalk(REPLIES[category], top_k, time.perf_counter() - started)
    question = strip_leading_greeting(body.question)
    if question != body.question:
        logger.info("Query: leading greeting stripped")

    # Load limits (small talk above never counts): the in-flight cap for every
    # caller first, then the remote-only per-minute window, so a refused busy
    # request does not use up a window slot.
    concurrency: ConcurrencyLimit = request.app.state.query_concurrency
    if not concurrency.try_acquire():
        logger.warning("Query refused: %d in flight (limit)", concurrency.limit)
        raise HTTPException(
            status_code=429, detail=BUSY,
            headers={"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)},
        )
    try:
        if is_remote(request):
            window: SlidingWindowLimit = request.app.state.public_query_window
            allowed, retry_after = window.try_acquire()
            if not allowed:
                logger.warning("Query refused: public per-minute limit reached")
                raise HTTPException(
                    status_code=429, detail=BUSY, headers={"Retry-After": str(retry_after)}
                )
        try:
            result = answer_question(
                question,
                state.retrieval_context,
                state.settings,
                top_k=body.top_k,
                chat_fn=functools.partial(chat, client=state.http_client),
            )
        except Exception as exc:
            for error_type, status_code, detail in QUERY_ERRORS:
                if isinstance(exc, error_type):
                    logger.warning("Query failed: %s -> HTTP %d", type(exc).__name__, status_code)
                    raise HTTPException(status_code=status_code, detail=detail) from exc
            raise
    finally:
        concurrency.release()
    logger.info(
        "Query: status=%s, top_k=%d, llm_called=%s, total %.2f s",
        result.status.value,
        result.top_k,
        result.llm_called,
        result.total_seconds,
    )
    return QueryResponse.from_answer(result)


def root_redirect() -> RedirectResponse:
    """``GET /``: HTTP 307 to the web UI (relative ``Location``, no host in it)."""
    return RedirectResponse(url=f"{UI_PATH}/", status_code=307)


def job_status(job_id: str, request: Request) -> JobResponse:
    """One job by id; 404 for an unknown or malformed id (not 32 lowercase hex)."""
    if JOB_ID_PATTERN.fullmatch(job_id) is None:
        raise HTTPException(status_code=404, detail=JOB_NOT_FOUND)
    job = get_api_state(request).ingest_context.store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=JOB_NOT_FOUND)
    return JobResponse.from_record(job)


# --- app factory -------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    *,
    model_loader: ModelLoader = load_embedding_model,
    http_client_factory: HttpClientFactory | None = None,
    inbox_runner: InboxRunner = ingest_inbox,
    single_file_runner: SingleFileRunner = ingest_one_file,
    configure_logging: bool = True,
    admin_clock: AdminClock = time.monotonic,
    query_clock: AdminClock = time.monotonic,
) -> FastAPI:
    """Build the FastAPI app; the pipeline is wired in its lifespan (see module docs).

    Args:
        settings: Settings to use; ``None`` means :func:`get_settings`.
        model_loader: Embedding model loader passed to the ingest context.
        http_client_factory: Builds the shared Ollama client; ``None`` means
            :func:`default_http_client`.
        inbox_runner: What a scan job runs (tests inject a fake).
        single_file_runner: What a ``POST /ingest`` job runs (tests inject a fake).
        configure_logging: Call :func:`setup_logging` at startup (tests pass
            ``False`` to keep pytest's logging untouched).
        admin_clock: Clock of the admin attempt limiter (tests inject a fake).
        query_clock: Clock of the public /query per-minute window (tests inject a fake).
    """
    app_settings = settings if settings is not None else get_settings()
    make_client = http_client_factory if http_client_factory is not None else default_http_client
    # Fail before anything else is built: a missing UI folder must never be silent.
    if not app_settings.web_dir.is_dir():
        raise WebUiDirError(
            f"Web UI folder not found: {app_settings.web_dir} "
            "(set RAG_WEB_DIR to an existing folder)"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if configure_logging:
            setup_logging(app_settings)
        started = time.perf_counter()
        logger.info("API starting: building the pipeline contexts")
        try:
            ingest_context = build_ingest_context(app_settings, model_loader=model_loader)
        except IngestionSetupError as exc:
            logger.error("API startup failed, server not started: %s", exc)
            raise
        try:
            recovered_jobs = ingest_context.store.recover_interrupted_jobs()
        except StatusStoreError as exc:
            logger.error("API startup failed, server not started: job recovery failed: %s", exc)
            raise
        logger.info("Startup recovery: %d interrupted job(s) marked failed", recovered_jobs)
        # After the recovery, so jobs it just marked failed are kept (they finished now).
        prune_old_jobs(ingest_context.store, app_settings.job_retention_days)
        # Upload leftovers of a crashed process (*.part only; never a PDF).
        remove_stale_part_files(app_settings.inbox_dir)
        http_client = make_client(app_settings)
        app.state.pipeline = ApiState(
            settings=app_settings,
            ingest_context=ingest_context,
            retrieval_context=retrieval_context_from(ingest_context),
            http_client=http_client,
            inbox_runner=inbox_runner,
            single_file_runner=single_file_runner,
        )
        logger.info(
            "API ready in %.2f s (embedding model %s, collection %s)",
            time.perf_counter() - started,
            ingest_context.embedding_model_name,
            ingest_context.collection.name,
        )
        try:
            yield
        finally:
            http_client.close()
            logger.info("API stopped: HTTP client closed")

    docs = app_settings.api_docs_enabled
    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    # Admin access (fail closed when no hash is configured); in memory, per process.
    app.state.admin_guard = build_admin_guard(app_settings.admin_password_hash, clock=admin_clock)
    # /query load limits (in memory, per process; see api/query_limits.py).
    app.state.query_concurrency = ConcurrencyLimit(app_settings.query_max_concurrent)
    app.state.public_query_window = SlidingWindowLimit(
        app_settings.public_query_per_minute, clock=query_clock
    )
    # HTTPException keeps FastAPI's default handler ({"detail": ...}, unchanged).
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(Exception, handle_unexpected_error)

    # Middleware order (add_middleware: the LAST added runs FIRST). A request passes:
    #   ServerErrorMiddleware (Starlette, outermost; runs handle_unexpected_error)
    #   -> TrustedHostMiddleware   bad Host -> 400, before anything reads the body
    #   -> CORSMiddleware          only when RAG_API_CORS_ORIGINS is set: answers
    #                              preflights, adds Access-Control-* headers
    #   -> ExposureGateMiddleware  remote + not a public route -> 404, app never runs
    #   -> BodySizeLimitMiddleware too large -> 413 (Content-Length: before reading)
    #   -> ExceptionMiddleware (HTTPException / RequestValidationError) -> routes
    # The Host check comes first: it needs no body and no limit lookup, so a
    # request with a bad Host is refused whatever its size. CORS sits outside the
    # gate so the gate's 404 and the app's errors carry CORS headers for an
    # allowed origin (the browser can read them); a preflight never reaches the app.
    app.add_middleware(
        BodySizeLimitMiddleware,
        default_max_bytes=app_settings.api_max_body_bytes,
        path_limits={UPLOAD_PATH: upload_body_limit(app_settings.max_pdf_bytes)},
    )
    app.add_middleware(ExposureGateMiddleware)
    if app_settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(app_settings.api_cors_origins),
            allow_methods=["POST", "GET", "OPTIONS"],
            allow_headers=["Content-Type"],  # never X-Admin-Password
            allow_credentials=False,
            max_age=600,
        )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(app_settings.api_allowed_hosts),
        www_redirect=False,
    )

    validation_422 = {"model": ValidationErrorResponse, "description": "Invalid request"}
    admin_errors: dict[int | str, dict[str, Any]] = {
        401: {"model": ErrorResponse, "description": "Missing or wrong admin password"},
        429: {"model": ErrorResponse, "description": "Too many failed attempts"},
        503: {"model": ErrorResponse, "description": "Admin access is not configured"},
    }
    app.add_api_route(
        "/documents",
        list_documents,
        methods=["GET"],
        response_model=DocumentsResponse,
        responses=admin_errors,
    )
    app.add_api_route(
        UPLOAD_PATH,
        upload_file,
        methods=["POST"],
        status_code=202,
        response_model=UploadResponse,
        responses={
            **admin_errors,
            409: {"model": ErrorResponse, "description": "Name already in the inbox"},
            413: {"model": ErrorResponse, "description": "File or body too large"},
            422: validation_422,
        },
    )
    app.add_api_route("/health", health, methods=["GET"], response_model=HealthResponse)
    app.add_api_route(
        "/ingest/scan",
        ingest_scan,
        methods=["POST"],
        status_code=202,
        response_model=ScanResponse,
    )
    app.add_api_route(
        "/ingest",
        ingest_file,
        methods=["POST"],
        status_code=202,
        response_model=IngestResponse,
        responses={
            404: {"model": ErrorResponse, "description": "No such file in the inbox"},
            409: {"model": IngestConflictResponse, "description": "Another job is active"},
            422: validation_422,
        },
    )
    app.add_api_route(
        "/status/{job_id}",
        job_status,
        methods=["GET"],
        response_model=JobResponse,
        responses={
            404: {"model": ErrorResponse, "description": "Unknown or malformed job id"},
            422: validation_422,
        },
    )
    app.add_api_route(
        "/query",
        query,
        methods=["POST"],
        response_model=QueryResponse,
        responses={
            422: validation_422,
            502: {"model": ErrorResponse, "description": "Invalid response from the LLM server"},
            503: {"model": ErrorResponse, "description": "Retrieval or LLM unavailable"},
            504: {"model": ErrorResponse, "description": "The LLM timed out"},
        },
    )
    app.add_api_route(
        "/", root_redirect, methods=["GET"], status_code=307, include_in_schema=False
    )
    # Static UI, mounted LAST so no API route is shadowed. It sits behind the same
    # middleware (TrustedHost, body limit). StaticFiles refuses paths that resolve
    # outside the folder; html=True serves index.html for /ui/.
    # Content types must not depend on the Windows registry (it can map .js to
    # text/plain, and browsers refuse ES modules served that way).
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("text/css", ".css")
    app.mount(
        UI_PATH, StaticFiles(directory=app_settings.web_dir, html=True), name="ui"
    )
    return app
