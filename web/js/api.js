// Pure helpers for the web UI: no DOM, no network, no globals.
// Tested with the built-in Node runner: node --test "web/tests/*.test.mjs"

/** The only accepted remote backend: a Cloudflare quick tunnel origin (no path, no port). */
export const TUNNEL_ORIGIN_PATTERN = /^https:\/\/[a-z0-9-]+\.trycloudflare\.com$/;

/** Hosts for which the UI is served by the API itself (same origin, relative URLs). */
const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost"]);

/** Longest question the server accepts (after trimming), in characters. */
export const MAX_QUESTION_CHARS = 1000;

/** Client-side request timeout in milliseconds (the server's LLM timeout is 120 s). */
export const REQUEST_TIMEOUT_MS = 130000;

export const NEUTRAL_MESSAGE = "Could not produce an answer grounded in the documents.";
export const UNEXPECTED_RESPONSE_MESSAGE = "The server sent a response the page could not read.";
export const NOT_CONFIGURED_MESSAGE = "Backend not configured";

/**
 * Where API requests go.
 *
 * "" (same origin) when the page host is 127.0.0.1 or localhost; otherwise the
 * ?api= value if it is a quick-tunnel origin; otherwise configDefault if it is
 * one; otherwise null (no backend: the UI disables asking).
 *
 * @param {string} locationHref the page URL (window.location.href)
 * @param {string|null|undefined} configDefault DEFAULT_API_BASE from config.js
 * @returns {string|null}
 */
export function resolveApiBase(locationHref, configDefault) {
  let url = null;
  try {
    url = new URL(String(locationHref));
  } catch {
    url = null;
  }
  if (url !== null) {
    if (LOCAL_HOSTS.has(url.hostname)) {
      return "";
    }
    const param = url.searchParams.get("api");
    if (isTunnelOrigin(param)) {
      return param;
    }
  }
  if (isTunnelOrigin(configDefault)) {
    return configDefault;
  }
  return null;
}

/**
 * True for an exact quick-tunnel origin string.
 * @param {unknown} value
 * @returns {boolean}
 */
export function isTunnelOrigin(value) {
  return typeof value === "string" && TUNNEL_ORIGIN_PATTERN.test(value);
}

/**
 * Citations as {filename, page_number}, first occurrence kept, order kept.
 * Entries without a string filename or an integer page are dropped.
 *
 * @param {unknown} citations the "citations" array of a /query response
 * @returns {{filename: string, page_number: number}[]}
 */
export function dedupeCitations(citations) {
  if (!Array.isArray(citations)) {
    return [];
  }
  const seen = new Set();
  const result = [];
  for (const item of citations) {
    if (item === null || typeof item !== "object") {
      continue;
    }
    const { filename, page_number: page } = item;
    if (typeof filename !== "string" || !Number.isInteger(page)) {
      continue;
    }
    const key = JSON.stringify([filename, page]);
    if (!seen.has(key)) {
      seen.add(key);
      result.push({ filename, page_number: page });
    }
  }
  return result;
}

/** Text of one citation line, e.g. "notes.pdf — page 4". */
export function citationLabel(citation) {
  return `${citation.filename} — page ${citation.page_number}`;
}

const STATUS_MESSAGES = new Map([
  [400, "The server refused the request."],
  [404, "The backend address does not look right."],
  [413, "The question is too long for the server."],
  [422, "The question was not accepted. Use 1 to 1000 characters."],
  [429, "Too many requests. Please wait a moment and try again."],
  [500, "The server hit an unexpected error. Please try again."],
  [502, "The language model returned an invalid response. Please try again."],
  [503, "The answering service is not available right now. Please try again later."],
  [504, "The language model took too long to answer. Please try again."],
]);

/**
 * A short user message for a failed request.
 *
 * @param {number|"network"|"timeout"} httpStatus an HTTP status code, or
 *   "network" (no response at all) / "timeout" (client timeout reached)
 * @returns {string}
 */
export function messageForStatus(httpStatus) {
  if (httpStatus === "network") {
    return "Could not reach the backend. Check that it is running.";
  }
  if (httpStatus === "timeout") {
    return "No answer within 130 seconds. Please try again.";
  }
  if (STATUS_MESSAGES.has(httpStatus)) {
    return STATUS_MESSAGES.get(httpStatus);
  }
  if (Number.isInteger(httpStatus) && httpStatus >= 500 && httpStatus <= 599) {
    return `The backend is not responding properly (HTTP ${httpStatus}). Please try again later.`;
  }
  if (Number.isInteger(httpStatus) && httpStatus >= 400 && httpStatus <= 499) {
    return `The request was refused (HTTP ${httpStatus}).`;
  }
  return "Something went wrong. Please try again.";
}

/**
 * Parse a response body that may not be JSON (proxy HTML pages, plain text).
 * Never throws. The body itself is never meant for display.
 *
 * @param {unknown} text the raw response text
 * @returns {{isJson: boolean, data: unknown, detail: string|null}}
 *   data is the parsed JSON (null if not JSON); detail is data.detail when it
 *   is a string (FastAPI's {"detail": "..."}), else null.
 */
export function parseErrorBody(text) {
  if (typeof text !== "string" || text.trim() === "") {
    return { isJson: false, data: null, detail: null };
  }
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return { isJson: false, data: null, detail: null };
  }
  const detail =
    data !== null && typeof data === "object" && typeof data.detail === "string"
      ? data.detail
      : null;
  return { isJson: true, data, detail };
}

/**
 * Client check of a question (the server is the authority).
 *
 * @param {unknown} raw textarea value
 * @returns {{ok: boolean, question: string, length: number}}
 *   length counts code points of the trimmed text, like the server.
 */
export function checkQuestion(raw) {
  const question = typeof raw === "string" ? raw.trim() : "";
  const length = [...question].length;
  return { ok: length >= 1 && length <= MAX_QUESTION_CHARS, question, length };
}

/**
 * What to show for a 200 /query body.
 *
 * @param {unknown} body parsed JSON
 * @returns {{kind: "answered"|"not_found"|"neutral"|"invalid", text: string,
 *   citations: {filename: string, page_number: number}[], seconds: number|null}}
 */
export function viewForAnswer(body) {
  if (body === null || typeof body !== "object" || typeof body.status !== "string") {
    return { kind: "invalid", text: UNEXPECTED_RESPONSE_MESSAGE, citations: [], seconds: null };
  }
  const total = body.timings !== null && typeof body.timings === "object"
    ? body.timings.total_seconds
    : null;
  const seconds = typeof total === "number" && Number.isFinite(total) ? total : null;
  if (body.status === "answered" && typeof body.answer === "string") {
    return {
      kind: "answered",
      text: body.answer,
      citations: dedupeCitations(body.citations),
      seconds,
    };
  }
  if (body.status === "not_found" && typeof body.answer === "string") {
    return { kind: "not_found", text: body.answer, citations: [], seconds };
  }
  if (["no_citations", "bad_citations", "empty"].includes(body.status)) {
    return { kind: "neutral", text: NEUTRAL_MESSAGE, citations: [], seconds };
  }
  return { kind: "invalid", text: UNEXPECTED_RESPONSE_MESSAGE, citations: [], seconds: null };
}

/** "Answered in 1.23 s" (null seconds -> ""). */
export function formatSeconds(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) {
    return "";
  }
  return `Answered in ${seconds.toFixed(2)} s`;
}
