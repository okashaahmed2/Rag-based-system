// Pure helpers for the admin panel: no DOM, no network, no globals, no password.
// Tested with: node --test "web/tests/*.test.mjs"

/** Poll interval and limit for an upload's ingest job. */
export const POLL_INTERVAL_MS = 1500;
export const POLL_LIMIT_MS = 10 * 60 * 1000;
/** Per-request timeouts (an upload may carry up to the server's PDF limit). */
export const REQUEST_TIMEOUT_MS = 30000;
export const UPLOAD_TIMEOUT_MS = 120000;

export const REMOTE_NOTE = "Admin works only on the computer running the backend.";
export const POLL_GAVE_UP_MESSAGE =
  "The file is saved, but ingestion is still running after 10 minutes. Refresh the list later.";
export const INVALID_RESPONSE_MESSAGE = "The server sent a response the page could not read.";

const JOB_ID = /^[0-9a-f]{32}$/;
const DOCUMENT_STATUSES = ["done", "needs_ocr", "failed", "processing", "pending"];

const STATUS_LABELS = new Map([
  ["done", "Done"],
  ["needs_ocr", "Needs OCR"],
  ["failed", "Failed"],
  ["processing", "Processing"],
  ["pending", "Pending"],
]);

/**
 * Display label of a document status (unknown -> "Unknown").
 * @param {unknown} status
 * @returns {string}
 */
export function statusLabel(status) {
  return STATUS_LABELS.get(status) ?? "Unknown";
}

const COMMON_ERRORS = new Map([
  [400, "The server refused the request."],
  [429, "Too many attempts. Try again in 15 minutes."],
  [500, "The server hit an unexpected error. Please try again."],
  [503, "Admin access is not configured on the server."],
  ["network", "Could not reach the backend. Check that it is running."],
  ["timeout", "The server did not answer in time. Please try again."],
]);

const CONTEXT_ERRORS = new Map([
  ["unlock:401", "Wrong password"],
  ["upload:409", "A file with this name is already waiting in the inbox."],
  ["upload:413", "The file is larger than the server allows."],
  ["upload:422", "The file was not accepted. Choose a PDF with a plain file name."],
  ["status:404", "The ingest job was not found."],
]);

/** Text shown when a 401 arrives after unlocking (the panel locks itself). */
export const SESSION_ENDED_MESSAGE = "Admin session ended. Unlock again.";

/**
 * A fixed message for a failed admin request; never the response body.
 *
 * @param {number|"network"|"timeout"} status HTTP status or a transport failure
 * @param {"unlock"|"documents"|"upload"|"status"} context the request that failed
 * @returns {string}
 */
export function adminErrorMessage(status, context) {
  const specific = CONTEXT_ERRORS.get(`${context}:${status}`);
  if (specific !== undefined) {
    return specific;
  }
  if (status === 401) {
    return SESSION_ENDED_MESSAGE;
  }
  if (COMMON_ERRORS.has(status)) {
    return COMMON_ERRORS.get(status);
  }
  if (Number.isInteger(status) && status >= 500 && status <= 599) {
    return `The backend is not responding properly (HTTP ${status}).`;
  }
  if (Number.isInteger(status) && status >= 400 && status <= 499) {
    return `The request was refused (HTTP ${status}).`;
  }
  return "Something went wrong. Please try again.";
}

/**
 * True when a 401 must lock the panel again (any request after unlocking).
 * @param {number|string} status
 * @param {string} context
 */
export function locksPanel(status, context) {
  return status === 401 && context !== "unlock";
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/**
 * What a 202 /upload body means.
 *
 * @param {unknown} body
 * @returns {{kind: "job", filename: string, jobId: string}
 *   | {kind: "saved", filename: string, note: string}
 *   | {kind: "invalid", message: string}}
 */
export function uploadResultView(body) {
  if (!isObject(body) || typeof body.filename !== "string" || body.filename === "") {
    return { kind: "invalid", message: INVALID_RESPONSE_MESSAGE };
  }
  if (typeof body.job_id === "string" && JOB_ID.test(body.job_id)) {
    return { kind: "job", filename: body.filename, jobId: body.job_id };
  }
  if (body.job_id === null) {
    const note = typeof body.note === "string" && body.note !== ""
      ? body.note
      : "Saved; it will be ingested by the next scan";
    return { kind: "saved", filename: body.filename, note };
  }
  return { kind: "invalid", message: INVALID_RESPONSE_MESSAGE };
}

/**
 * True when polling must stop: the job succeeded or failed, or the body is not
 * a job at all (an unreadable body never keeps the page polling).
 * @param {unknown} job a GET /status body
 * @returns {boolean}
 */
export function isJobFinished(job) {
  if (!isObject(job)) {
    return true;
  }
  return !(job.status === "queued" || job.status === "running");
}

/**
 * The outcome of one file in a finished job's summary.
 *
 * @param {unknown} summary JobResponse.summary
 * @param {string} filename the uploaded file's saved name
 * @returns {{kind: "done"|"needs_ocr"|"failed"|"skipped", attempts: number|null,
 *   reason: string|null} | {kind: "missing"}}
 *   reason: skip_reason for skipped, error for failed (server text, shown with
 *   textContent only), else null
 */
export function fileOutcomeFromSummary(summary, filename) {
  if (!isObject(summary) || !Array.isArray(summary.files)) {
    return { kind: "missing" };
  }
  const entry = summary.files.find((item) => isObject(item) && item.filename === filename);
  if (entry === undefined || !["done", "needs_ocr", "failed", "skipped"].includes(entry.outcome)) {
    return { kind: "missing" };
  }
  const attempts = Number.isInteger(entry.attempts) ? entry.attempts : null;
  let reason = null;
  if (entry.outcome === "skipped" && typeof entry.skip_reason === "string") {
    reason = entry.skip_reason;
  } else if (entry.outcome === "failed" && typeof entry.error === "string") {
    reason = entry.error;
  }
  return { kind: entry.outcome, attempts, reason };
}

/**
 * The sentence shown for a finished upload.
 *
 * @param {ReturnType<typeof fileOutcomeFromSummary>} outcome
 * @param {string} filename
 * @param {number|null} chunks chunk count from the refreshed documents list, if known
 * @param {unknown} jobStatus the job's own status ("succeeded" / "failed")
 * @returns {string}
 */
export function outcomeText(outcome, filename, chunks, jobStatus) {
  if (jobStatus === "failed") {
    return `${filename}: the ingest job failed. See the server log.`;
  }
  switch (outcome.kind) {
    case "done":
      return Number.isInteger(chunks)
        ? `${filename}: done, ${chunks} chunk${chunks === 1 ? "" : "s"}.`
        : `${filename}: done.`;
    case "needs_ocr":
      return `${filename}: no extractable text (needs OCR).`;
    case "failed":
      return outcome.reason
        ? `${filename}: failed (${outcome.reason}).`
        : `${filename}: failed.`;
    case "skipped":
      return outcome.reason
        ? `${filename}: skipped (${outcome.reason}).`
        : `${filename}: skipped.`;
    default:
      return `${filename}: finished; see the document list.`;
  }
}

function pad2(value) {
  return String(value).padStart(2, "0");
}

/**
 * Local date and time of an ISO timestamp.
 *
 * @param {unknown} iso e.g. "2026-11-29T12:25:33.123456Z"
 * @returns {{date: string, time: string, text: string} | null}
 *   date "YYYY-MM-DD" and time "HH:MM" in the viewer's time zone; null if invalid
 */
export function formatTimestamp(iso) {
  if (typeof iso !== "string" || iso === "") {
    return null;
  }
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  const date = `${parsed.getFullYear()}-${pad2(parsed.getMonth() + 1)}-${pad2(parsed.getDate())}`;
  const time = `${pad2(parsed.getHours())}:${pad2(parsed.getMinutes())}`;
  return { date, time, text: `${date} ${time}` };
}

/**
 * Validate a GET /documents body and turn it into table rows.
 *
 * @param {unknown} body
 * @returns {{kind: "rows", rows: object[]} | {kind: "empty"} | {kind: "invalid", message: string}}
 *   rows: {docId, filename, status, statusLabel, chunks, attempts, updated, error}
 */
export function documentsView(body) {
  if (!isObject(body) || !Array.isArray(body.documents)) {
    return { kind: "invalid", message: INVALID_RESPONSE_MESSAGE };
  }
  const rows = [];
  for (const item of body.documents) {
    if (
      !isObject(item)
      || typeof item.doc_id !== "string"
      || typeof item.filename !== "string"
      || !DOCUMENT_STATUSES.includes(item.status)
      || !Number.isInteger(item.attempts)
      || !(item.chunk_count === null || Number.isInteger(item.chunk_count))
      || !(item.error_message === null || typeof item.error_message === "string")
      || typeof item.updated_at !== "string"
    ) {
      return { kind: "invalid", message: INVALID_RESPONSE_MESSAGE };
    }
    const updated = formatTimestamp(item.updated_at);
    rows.push({
      docId: item.doc_id,
      filename: item.filename,
      status: item.status,
      statusLabel: statusLabel(item.status),
      chunks: item.chunk_count,
      attempts: item.attempts,
      updated: updated === null ? "" : updated.text,
      error: item.error_message ?? "",
    });
  }
  return rows.length === 0 ? { kind: "empty" } : { kind: "rows", rows };
}

/**
 * Second line of a document item: "17 chunks · 1 attempt · 2026-11-29 20:23".
 * A null chunk count reads "no chunks"; an empty updated text is left out.
 *
 * @param {{chunks: number|null, attempts: number, updated: string}} row a documentsView row
 * @returns {string}
 */
export function documentMetaText(row) {
  const chunks = row.chunks === null
    ? "no chunks"
    : `${row.chunks} chunk${row.chunks === 1 ? "" : "s"}`;
  const attempts = `${row.attempts} attempt${row.attempts === 1 ? "" : "s"}`;
  const parts = [chunks, attempts];
  if (row.updated) {
    parts.push(row.updated);
  }
  return parts.join(" · ");
}

/**
 * Chunk count of a file from documentsView rows (first row with that name).
 * @param {{kind: string, rows?: object[]}} view
 * @param {string} filename
 * @returns {number|null}
 */
export function chunksForFile(view, filename) {
  if (view.kind !== "rows") {
    return null;
  }
  const row = view.rows.find((r) => r.filename === filename);
  return row !== undefined && Number.isInteger(row.chunks) ? row.chunks : null;
}
