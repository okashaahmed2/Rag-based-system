"""``GET /documents`` (admin only): the document register from SQLite.

One entry per document with its status fields, newest change first. No local
paths (``error_message`` is stored path-free since Phase 12 Step B1; older
rows are not migrated) and no chunk text.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import Depends, Request
from pydantic import BaseModel

from rag_pipeline.api.admin import require_admin
from rag_pipeline.status_db import DocumentRecord, DocumentStatus, StatusStore


class DocumentItem(BaseModel):
    """One registered document."""

    doc_id: str
    filename: str
    status: DocumentStatus
    attempts: int
    chunk_count: int | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: DocumentRecord) -> DocumentItem:
        return cls(
            doc_id=record.doc_id,
            filename=record.filename,
            status=record.status,
            attempts=record.attempts,
            chunk_count=record.chunk_count,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class DocumentsResponse(BaseModel):
    """``GET /documents``: every document, ``updated_at`` newest first."""

    documents: list[DocumentItem]


def documents_newest_first(store: StatusStore) -> list[DocumentItem]:
    """All documents sorted by ``updated_at`` descending (``doc_id`` breaks ties)."""
    records = sorted(store.list_documents(), key=lambda r: r.doc_id)
    records.sort(key=lambda r: r.updated_at, reverse=True)
    return [DocumentItem.from_record(record) for record in records]


def list_documents(request: Request, _admin: None = Depends(require_admin)) -> DocumentsResponse:
    """Every registered document (admin password required)."""
    store: StatusStore = request.app.state.pipeline.ingest_context.store
    return DocumentsResponse(documents=documents_newest_first(store))
