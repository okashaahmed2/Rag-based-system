// Phase 13 Step B2 admin helpers. Run: node --test "web/tests/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  INVALID_RESPONSE_MESSAGE,
  POLL_INTERVAL_MS,
  POLL_LIMIT_MS,
  REMOTE_NOTE,
  SESSION_ENDED_MESSAGE,
  adminErrorMessage,
  chunksForFile,
  documentMetaText,
  documentsView,
  fileOutcomeFromSummary,
  formatTimestamp,
  isJobFinished,
  locksPanel,
  outcomeText,
  statusLabel,
  uploadResultView,
} from "../js/admin.js";

const JOB = "0123456789abcdef0123456789abcdef";

// --- constants -----------------------------------------------------------------

test("polling and note constants", () => {
  assert.equal(POLL_INTERVAL_MS, 1500);
  assert.equal(POLL_LIMIT_MS, 600000);
  assert.equal(REMOTE_NOTE, "Admin works only on the computer running the backend.");
});

// --- statusLabel ----------------------------------------------------------------

test("statusLabel for every status and unknown", () => {
  assert.equal(statusLabel("done"), "Done");
  assert.equal(statusLabel("needs_ocr"), "Needs OCR");
  assert.equal(statusLabel("failed"), "Failed");
  assert.equal(statusLabel("processing"), "Processing");
  assert.equal(statusLabel("pending"), "Pending");
  for (const value of ["queued", "", null, undefined, 3]) {
    assert.equal(statusLabel(value), "Unknown");
  }
});

// --- adminErrorMessage / locksPanel ----------------------------------------------

test("unlock errors", () => {
  assert.equal(adminErrorMessage(401, "unlock"), "Wrong password");
  assert.equal(adminErrorMessage(429, "unlock"), "Too many attempts. Try again in 15 minutes.");
  assert.equal(adminErrorMessage(503, "unlock"), "Admin access is not configured on the server.");
  assert.match(adminErrorMessage("network", "unlock"), /reach the backend/);
  assert.match(adminErrorMessage("timeout", "unlock"), /did not answer in time/);
});

test("a 401 after unlocking means the session ended", () => {
  for (const context of ["documents", "upload", "status"]) {
    assert.equal(adminErrorMessage(401, context), SESSION_ENDED_MESSAGE);
  }
});

test("upload errors", () => {
  assert.match(adminErrorMessage(409, "upload"), /already waiting in the inbox/);
  assert.match(adminErrorMessage(413, "upload"), /larger than the server allows/);
  assert.match(adminErrorMessage(422, "upload"), /not accepted/);
  assert.equal(adminErrorMessage(429, "upload"), "Too many attempts. Try again in 15 minutes.");
  assert.equal(adminErrorMessage(503, "upload"), "Admin access is not configured on the server.");
});

test("status and generic errors", () => {
  assert.match(adminErrorMessage(404, "status"), /job was not found/);
  assert.equal(adminErrorMessage(400, "documents"), "The server refused the request.");
  assert.match(adminErrorMessage(500, "documents"), /unexpected error/);
  assert.match(adminErrorMessage(502, "documents"), /HTTP 502/);
  assert.match(adminErrorMessage(404, "upload"), /HTTP 404/);
  assert.match(adminErrorMessage(409, "documents"), /HTTP 409/);
  assert.equal(adminErrorMessage(undefined, "documents"), "Something went wrong. Please try again.");
});

test("locksPanel only for a 401 outside unlock", () => {
  assert.equal(locksPanel(401, "documents"), true);
  assert.equal(locksPanel(401, "upload"), true);
  assert.equal(locksPanel(401, "status"), true);
  assert.equal(locksPanel(401, "unlock"), false);
  assert.equal(locksPanel(429, "upload"), false);
  assert.equal(locksPanel("network", "status"), false);
});

// --- uploadResultView -------------------------------------------------------------

test("upload with a job", () => {
  assert.deepEqual(
    uploadResultView({ filename: "a.pdf", job_id: JOB, status: "queued", note: null }),
    { kind: "job", filename: "a.pdf", jobId: JOB },
  );
});

test("upload saved for the next scan", () => {
  assert.deepEqual(
    uploadResultView({ filename: "a.pdf", job_id: null, status: null, note: "Saved; later" }),
    { kind: "saved", filename: "a.pdf", note: "Saved; later" },
  );
  assert.deepEqual(
    uploadResultView({ filename: "a.pdf", job_id: null, status: null, note: null }),
    { kind: "saved", filename: "a.pdf", note: "Saved; it will be ingested by the next scan" },
  );
});

test("invalid upload bodies", () => {
  for (const body of [null, [], "x", {}, { filename: "" }, { filename: 3, job_id: JOB },
    { filename: "a.pdf", job_id: "../etc" }, { filename: "a.pdf", job_id: JOB.toUpperCase() },
    { filename: "a.pdf" }]) {
    assert.deepEqual(uploadResultView(body), { kind: "invalid", message: INVALID_RESPONSE_MESSAGE });
  }
});

// --- isJobFinished ----------------------------------------------------------------

test("isJobFinished", () => {
  assert.equal(isJobFinished({ status: "queued" }), false);
  assert.equal(isJobFinished({ status: "running" }), false);
  assert.equal(isJobFinished({ status: "succeeded" }), true);
  assert.equal(isJobFinished({ status: "failed" }), true);
  assert.equal(isJobFinished({ status: "weird" }), true);
  assert.equal(isJobFinished(null), true);
  assert.equal(isJobFinished([]), true);
});

// --- fileOutcomeFromSummary / outcomeText -------------------------------------------

const summary = {
  files: [
    { filename: "other.pdf", outcome: "done", attempts: 1 },
    { filename: "a.pdf", outcome: "done", attempts: 1 },
    { filename: "b.pdf", outcome: "skipped", attempts: 1, skip_reason: "already ingested" },
    { filename: "c.pdf", outcome: "failed", attempts: 2, error: "PdfExtractionError: bad" },
    { filename: "d.pdf", outcome: "needs_ocr", attempts: 1 },
    { filename: "e.pdf", outcome: "failed", attempts: "x" },
    { filename: "f.pdf", outcome: "skipped" },
    { filename: "g.pdf", outcome: "strange" },
  ],
};

test("fileOutcomeFromSummary for each outcome", () => {
  assert.deepEqual(fileOutcomeFromSummary(summary, "a.pdf"), { kind: "done", attempts: 1, reason: null });
  assert.deepEqual(fileOutcomeFromSummary(summary, "b.pdf"),
    { kind: "skipped", attempts: 1, reason: "already ingested" });
  assert.deepEqual(fileOutcomeFromSummary(summary, "c.pdf"),
    { kind: "failed", attempts: 2, reason: "PdfExtractionError: bad" });
  assert.deepEqual(fileOutcomeFromSummary(summary, "d.pdf"), { kind: "needs_ocr", attempts: 1, reason: null });
  assert.deepEqual(fileOutcomeFromSummary(summary, "e.pdf"), { kind: "failed", attempts: null, reason: null });
  assert.deepEqual(fileOutcomeFromSummary(summary, "f.pdf"), { kind: "skipped", attempts: null, reason: null });
});

test("fileOutcomeFromSummary missing cases", () => {
  assert.deepEqual(fileOutcomeFromSummary(summary, "g.pdf"), { kind: "missing" });
  assert.deepEqual(fileOutcomeFromSummary(summary, "zzz.pdf"), { kind: "missing" });
  assert.deepEqual(fileOutcomeFromSummary(null, "a.pdf"), { kind: "missing" });
  assert.deepEqual(fileOutcomeFromSummary({ files: "x" }, "a.pdf"), { kind: "missing" });
  assert.deepEqual(fileOutcomeFromSummary({ files: [null, 3] }, "a.pdf"), { kind: "missing" });
});

test("outcomeText", () => {
  const done = { kind: "done", attempts: 1, reason: null };
  assert.equal(outcomeText(done, "a.pdf", 17, "succeeded"), "a.pdf: done, 17 chunks.");
  assert.equal(outcomeText(done, "a.pdf", 1, "succeeded"), "a.pdf: done, 1 chunk.");
  assert.equal(outcomeText(done, "a.pdf", null, "succeeded"), "a.pdf: done.");
  assert.equal(outcomeText({ kind: "needs_ocr" }, "a.pdf", 0, "succeeded"),
    "a.pdf: no extractable text (needs OCR).");
  assert.equal(outcomeText({ kind: "failed", reason: "X" }, "a.pdf", null, "succeeded"),
    "a.pdf: failed (X).");
  assert.equal(outcomeText({ kind: "failed", reason: null }, "a.pdf", null, "succeeded"), "a.pdf: failed.");
  assert.equal(outcomeText({ kind: "skipped", reason: "already ingested" }, "a.pdf", null, "succeeded"),
    "a.pdf: skipped (already ingested).");
  assert.equal(outcomeText({ kind: "skipped", reason: null }, "a.pdf", null, "succeeded"), "a.pdf: skipped.");
  assert.equal(outcomeText({ kind: "missing" }, "a.pdf", null, "succeeded"),
    "a.pdf: finished; see the document list.");
  assert.equal(outcomeText(done, "a.pdf", 17, "failed"), "a.pdf: the ingest job failed. See the server log.");
});

// --- formatTimestamp ----------------------------------------------------------------

test("formatTimestamp uses the local date and time parts", () => {
  const iso = "2026-11-29T12:25:33.123456+00:00";
  const expected = new Date(iso);
  const pad = (n) => String(n).padStart(2, "0");
  const result = formatTimestamp(iso);
  assert.equal(result.date,
    `${expected.getFullYear()}-${pad(expected.getMonth() + 1)}-${pad(expected.getDate())}`);
  assert.equal(result.time, `${pad(expected.getHours())}:${pad(expected.getMinutes())}`);
  assert.equal(result.text, `${result.date} ${result.time}`);
  assert.match(result.date, /^\d{4}-\d{2}-\d{2}$/);
  assert.match(result.time, /^\d{2}:\d{2}$/);
});

test("formatTimestamp rejects invalid input", () => {
  for (const value of ["", "not a date", null, undefined, 12345, {}]) {
    assert.equal(formatTimestamp(value), null);
  }
});

// --- documentsView / chunksForFile ---------------------------------------------------

const doc = (over = {}) => ({
  doc_id: "d".repeat(64),
  filename: "Lecture07.pdf",
  status: "done",
  attempts: 1,
  chunk_count: 17,
  error_message: null,
  created_at: "2026-11-29T10:00:00+00:00",
  updated_at: "2026-11-29T10:00:05+00:00",
  ...over,
});

test("documentsView rows", () => {
  const view = documentsView({ documents: [doc(), doc({ filename: "x.pdf", status: "failed",
    chunk_count: null, attempts: 3, error_message: "PdfExtractionError: bad" })] });
  assert.equal(view.kind, "rows");
  assert.equal(view.rows.length, 2);
  assert.deepEqual(Object.keys(view.rows[0]).sort(),
    ["attempts", "chunks", "docId", "error", "filename", "status", "statusLabel", "updated"]);
  assert.equal(view.rows[0].statusLabel, "Done");
  assert.equal(view.rows[0].chunks, 17);
  assert.equal(view.rows[0].error, "");
  assert.equal(view.rows[0].updated, formatTimestamp("2026-11-29T10:00:05+00:00").text);
  assert.equal(view.rows[1].chunks, null);
  assert.equal(view.rows[1].error, "PdfExtractionError: bad");
});

test("documentsView with every status", () => {
  for (const status of ["done", "needs_ocr", "failed", "processing", "pending"]) {
    assert.equal(documentsView({ documents: [doc({ status })] }).kind, "rows", status);
  }
});

test("documentsView empty", () => {
  assert.deepEqual(documentsView({ documents: [] }), { kind: "empty" });
});

test("documentsView invalid shapes", () => {
  const bad = [
    null, [], "x", {}, { documents: "x" }, { documents: [null] },
    { documents: [doc({ status: "queued" })] },
    { documents: [doc({ doc_id: 1 })] },
    { documents: [doc({ filename: null })] },
    { documents: [doc({ attempts: "1" })] },
    { documents: [doc({ chunk_count: "17" })] },
    { documents: [doc({ error_message: 5 })] },
    { documents: [doc({ updated_at: null })] },
    { documents: [doc(), doc({ status: "bad" })] },
  ];
  for (const body of bad) {
    assert.deepEqual(documentsView(body), { kind: "invalid", message: INVALID_RESPONSE_MESSAGE });
  }
});

test("documentsView keeps an unparsable timestamp as empty text", () => {
  assert.equal(documentsView({ documents: [doc({ updated_at: "garbage" })] }).rows[0].updated, "");
});

test("documentMetaText", () => {
  assert.equal(documentMetaText({ chunks: 17, attempts: 1, updated: "2026-11-29 20:23" }),
    "17 chunks · 1 attempt · 2026-11-29 20:23");
  assert.equal(documentMetaText({ chunks: 1, attempts: 3, updated: "2026-11-29 20:23" }),
    "1 chunk · 3 attempts · 2026-11-29 20:23");
  assert.equal(documentMetaText({ chunks: 0, attempts: 2, updated: "" }), "0 chunks · 2 attempts");
  assert.equal(documentMetaText({ chunks: null, attempts: 1, updated: "x" }), "no chunks · 1 attempt · x");
});

test("documentMetaText works on documentsView rows", () => {
  const [row] = documentsView({ documents: [doc()] }).rows;
  assert.equal(documentMetaText(row), `17 chunks · 1 attempt · ${row.updated}`);
});

test("chunksForFile", () => {
  const view = documentsView({ documents: [doc(), doc({ filename: "n.pdf", chunk_count: null })] });
  assert.equal(chunksForFile(view, "Lecture07.pdf"), 17);
  assert.equal(chunksForFile(view, "n.pdf"), null);
  assert.equal(chunksForFile(view, "missing.pdf"), null);
  assert.equal(chunksForFile({ kind: "empty" }, "Lecture07.pdf"), null);
});
