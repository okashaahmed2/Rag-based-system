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
 * @returns {{kind: "answered"|"not_found"|"smalltalk"|"neutral"|"invalid", text: string,
 *   citations: {filename: string, page_number: number}[], seconds: number|null,
 *   segments: ({type: "text", text: string}|{type: "marker", n: number})[]}}
 *   segments: the answer split by splitAnswerWithMarkers (answered only;
 *   otherwise one text segment holding text)
 */
export function viewForAnswer(body) {
  const view = baseViewForAnswer(body);
  const segments = view.kind === "answered"
    ? splitAnswerWithMarkers(body.answer, body.citations)
    : [{ type: "text", text: view.text }];
  return { ...view, segments };
}

function baseViewForAnswer(body) {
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
  if (body.status === "smalltalk" && typeof body.answer === "string") {
    // Fixed server reply: normal answer style, no sources, no markers.
    return { kind: "smalltalk", text: body.answer, citations: [], seconds };
  }
  if (["no_citations", "bad_citations", "empty"].includes(body.status)) {
    return { kind: "neutral", text: NEUTRAL_MESSAGE, citations: [], seconds };
  }
  return { kind: "invalid", text: UNEXPECTED_RESPONSE_MESSAGE, citations: [], seconds: null };
}

// --- keyboard --------------------------------------------------------------------

/**
 * What a key press in the question box does.
 *
 * Enter sends, Shift+Enter inserts a new line. Enter is ignored while an IME
 * composition is active (Enter confirms the composition) and while a request
 * is running. Any other key: "ignore" (the browser's default applies).
 *
 * @param {{key: string, shiftKey?: boolean, isComposing?: boolean, busy?: boolean}} event
 * @returns {"submit"|"newline"|"ignore"}
 */
export function keyAction({ key, shiftKey = false, isComposing = false, busy = false }) {
  if (key !== "Enter" || isComposing) {
    return "ignore";
  }
  if (shiftKey) {
    return "newline";
  }
  return busy ? "ignore" : "submit";
}

// --- voice input -----------------------------------------------------------------

const SPEECH_ERRORS = new Map([
  ["not-allowed", "Microphone permission was denied. Allow it in the browser to use voice input."],
  ["service-not-allowed", "Microphone permission was denied. Allow it in the browser to use voice input."],
  ["no-speech", "No speech was heard. Please try again."],
  ["audio-capture", "No microphone was found."],
  ["network", "The voice service is not available right now."],
  ["aborted", null],
]);

/**
 * A fixed message for a SpeechRecognition error code; null = stay silent.
 * @param {unknown} code SpeechRecognitionErrorEvent.error
 * @returns {string|null}
 */
export function speechErrorMessage(code) {
  if (SPEECH_ERRORS.has(code)) {
    return SPEECH_ERRORS.get(code);
  }
  return "Voice input stopped because of an error.";
}

/**
 * The SpeechRecognition constructor of a window-like object, or null.
 * @param {object|null|undefined} scope e.g. window
 * @returns {Function|null}
 */
export function getSpeechRecognition(scope) {
  if (scope === null || typeof scope !== "object") {
    return null;
  }
  const candidate = scope.SpeechRecognition ?? scope.webkitSpeechRecognition;
  return typeof candidate === "function" ? candidate : null;
}

/**
 * Text after voice input: the transcript appended with one space, never replacing.
 * @param {string} existing text in the box when listening started
 * @param {string} transcript recognized text so far
 * @returns {string}
 */
export function appendTranscript(existing, transcript) {
  const before = typeof existing === "string" ? existing : "";
  const spoken = typeof transcript === "string" ? transcript.trim() : "";
  if (spoken === "") {
    return before;
  }
  if (before.trim() === "") {
    return spoken;
  }
  return `${before.replace(/\s+$/, "")} ${spoken}`;
}

// --- citation markers ------------------------------------------------------------

/** A citation group as the server accepts it: [S1], [s1], [ S1 ], [S1, S3]. */
const CITATION_GROUP = /\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]/gi;
const CITATION_NUMBER = /S(\d+)/gi;

function citationKey(filename, page) {
  return JSON.stringify([filename, page]);
}

/**
 * Split an answer into text and source markers.
 *
 * Each [S<n>] becomes {type: "marker", n} where n is the 1-based position of
 * that source's file + page in dedupeCitations(citations) (the numbered
 * Sources list). S numbers not among the citations are dropped. Repeated
 * markers with nothing between them collapse into one; spaces directly
 * before a marker are removed.
 *
 * @param {unknown} answer the answer text
 * @param {unknown} citations the "citations" array of a /query response
 * @returns {({type: "text", text: string}|{type: "marker", n: number})[]}
 */
export function splitAnswerWithMarkers(answer, citations) {
  if (typeof answer !== "string" || answer === "") {
    return [];
  }
  const numbered = dedupeCitations(citations);
  const positionByKey = new Map(
    numbered.map((c, index) => [citationKey(c.filename, c.page_number), index + 1]),
  );
  const positionBySource = new Map();
  for (const item of Array.isArray(citations) ? citations : []) {
    if (item === null || typeof item !== "object" || !Number.isInteger(item.source_number)) {
      continue;
    }
    const position = positionByKey.get(citationKey(item.filename, item.page_number));
    if (position !== undefined && !positionBySource.has(item.source_number)) {
      positionBySource.set(item.source_number, position);
    }
  }

  const segments = [];
  // True right after a citation group that produced no marker (all unknown).
  let afterDroppedGroup = false;
  const pushText = (text) => {
    if (text === "") {
      return;
    }
    const last = segments[segments.length - 1];
    if (last && last.type === "text") {
      if (afterDroppedGroup && !/^\s/.test(text)) {
        last.text = last.text.replace(/\s+$/, ""); // "Only [S7]." -> "Only."
      }
      const joined = /\s$/.test(last.text) ? text.replace(/^\s+/, "") : text;
      last.text += joined;
    } else {
      segments.push({ type: "text", text });
    }
  };
  const pushMarker = (n) => {
    const last = segments[segments.length - 1];
    if (last && last.type === "text") {
      last.text = last.text.replace(/\s+$/, "");
      if (last.text === "") {
        segments.pop();
      }
    }
    const previous = segments[segments.length - 1];
    if (previous && previous.type === "marker" && previous.n === n) {
      return;
    }
    segments.push({ type: "marker", n });
  };

  let cursor = 0;
  for (const match of answer.matchAll(CITATION_GROUP)) {
    pushText(answer.slice(cursor, match.index));
    afterDroppedGroup = true;
    for (const number of match[0].matchAll(CITATION_NUMBER)) {
      const position = positionBySource.get(Number(number[1]));
      if (position !== undefined) {
        pushMarker(position);
        afterDroppedGroup = false;
      }
    }
    cursor = match.index + match[0].length;
  }
  pushText(answer.slice(cursor));
  const last = segments[segments.length - 1];
  if (last && last.type === "text") {
    last.text = last.text.replace(/\s+$/, "");
    if (last.text === "") {
      segments.pop();
    }
  }
  return segments;
}

/** "Answered in 1.23 s" (null seconds -> ""). */
export function formatSeconds(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) {
    return "";
  }
  return `Answered in ${seconds.toFixed(2)} s`;
}
