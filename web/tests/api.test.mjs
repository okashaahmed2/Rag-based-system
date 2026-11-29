// Run: node --test "web/tests/*.test.mjs"   (built-in runner, no packages)
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  MAX_QUESTION_CHARS,
  NEUTRAL_MESSAGE,
  UNEXPECTED_RESPONSE_MESSAGE,
  appendTranscript,
  checkQuestion,
  citationLabel,
  dedupeCitations,
  formatSeconds,
  getSpeechRecognition,
  isTunnelOrigin,
  keyAction,
  messageForStatus,
  parseErrorBody,
  resolveApiBase,
  speechErrorMessage,
  splitAnswerWithMarkers,
  viewForAnswer,
} from "../js/api.js";
import { DEFAULT_API_BASE } from "../config.js";

const TUNNEL = "https://abc-123.trycloudflare.com";
const VERCEL = "https://rag-ui.vercel.app/";

// --- resolveApiBase ------------------------------------------------------------

test("local hosts use the same origin", () => {
  assert.equal(resolveApiBase("http://127.0.0.1:8000/ui/", null), "");
  assert.equal(resolveApiBase("http://localhost:8000/ui/", null), "");
  assert.equal(resolveApiBase("http://localhost/ui/?api=" + TUNNEL, TUNNEL), "");
});

test("a valid tunnel in ?api= is used", () => {
  assert.equal(resolveApiBase(`${VERCEL}?api=${encodeURIComponent(TUNNEL)}`, null), TUNNEL);
  assert.equal(resolveApiBase(`${VERCEL}?api=${TUNNEL}`, null), TUNNEL);
});

test("invalid ?api= values are refused", () => {
  const bad = [
    "http://abc.trycloudflare.com",
    "https://abc.trycloudflare.com/",
    "https://abc.trycloudflare.com/query",
    "https://abc.trycloudflare.com:8443",
    "https://evil.example",
    "https://abc.trycloudflare.com.evil.example",
    "https://trycloudflare.com",
    "https://a.b.trycloudflare.com",
    "https://ABC.trycloudflare.com",
    "https://abc.trycloudflare.com?x=1",
    " https://abc.trycloudflare.com",
    "javascript:alert(1)",
    "",
  ];
  for (const value of bad) {
    assert.equal(resolveApiBase(`${VERCEL}?api=${encodeURIComponent(value)}`, null), null, value);
  }
});

test("missing ?api= falls back to a valid config default", () => {
  assert.equal(resolveApiBase(VERCEL, TUNNEL), TUNNEL);
  assert.equal(resolveApiBase(`${VERCEL}?api=https://evil.example`, TUNNEL), TUNNEL);
});

test("no valid source gives null", () => {
  assert.equal(resolveApiBase(VERCEL, null), null);
  assert.equal(resolveApiBase(VERCEL, undefined), null);
  assert.equal(resolveApiBase(VERCEL, "https://evil.example"), null);
  assert.equal(resolveApiBase(VERCEL, "http://abc.trycloudflare.com"), null);
  assert.equal(resolveApiBase("not a url", null), null);
  assert.equal(resolveApiBase("not a url", TUNNEL), TUNNEL);
});

test("hosts that only look local are not local", () => {
  assert.equal(resolveApiBase("https://127.0.0.1.evil.example/", null), null);
  assert.equal(resolveApiBase("https://localhost.evil.example/", null), null);
});

test("config default is null", () => {
  assert.equal(DEFAULT_API_BASE, null);
});

test("isTunnelOrigin only accepts strings", () => {
  assert.equal(isTunnelOrigin(TUNNEL), true);
  assert.equal(isTunnelOrigin(null), false);
  assert.equal(isTunnelOrigin(42), false);
});

// --- dedupeCitations -----------------------------------------------------------

test("citations are deduplicated in order", () => {
  const input = [
    { source_number: 1, doc_id: "a", filename: "b.pdf", page_number: 4 },
    { source_number: 2, doc_id: "a", filename: "a.pdf", page_number: 2 },
    { source_number: 3, doc_id: "a", filename: "b.pdf", page_number: 4 },
    { source_number: 4, doc_id: "a", filename: "b.pdf", page_number: 5 },
  ];
  assert.deepEqual(dedupeCitations(input), [
    { filename: "b.pdf", page_number: 4 },
    { filename: "a.pdf", page_number: 2 },
    { filename: "b.pdf", page_number: 5 },
  ]);
});

test("malformed citations are dropped", () => {
  assert.deepEqual(dedupeCitations(null), []);
  assert.deepEqual(dedupeCitations("x"), []);
  assert.deepEqual(
    dedupeCitations([null, 3, { filename: 1, page_number: 2 }, { filename: "a", page_number: "2" },
      { filename: "a", page_number: 1.5 }, { filename: "ok.pdf", page_number: 1 }]),
    [{ filename: "ok.pdf", page_number: 1 }],
  );
});

test("a filename with a separator-like text stays distinct", () => {
  const input = [{ filename: "a,1", page_number: 2 }, { filename: "a", page_number: 12 }];
  assert.equal(dedupeCitations(input).length, 2);
});

test("citation label", () => {
  assert.equal(citationLabel({ filename: "x.pdf", page_number: 3 }), "x.pdf — page 3");
});

// --- messageForStatus ----------------------------------------------------------

test("known status codes have their own message", () => {
  const codes = [400, 404, 413, 422, 429, 500, 502, 503, 504];
  const messages = codes.map((code) => messageForStatus(code));
  assert.equal(new Set(messages).size, codes.length);
  for (const message of messages) {
    assert.ok(message.length > 0);
  }
});

test("network, timeout and unknown codes", () => {
  assert.match(messageForStatus("network"), /reach the backend/);
  assert.match(messageForStatus("timeout"), /130 seconds/);
  assert.match(messageForStatus(530), /HTTP 530/);
  assert.match(messageForStatus(418), /HTTP 418/);
  assert.equal(messageForStatus(undefined), "Something went wrong. Please try again.");
});

// --- parseErrorBody ------------------------------------------------------------

test("JSON body with a detail string", () => {
  assert.deepEqual(parseErrorBody('{"detail": "LLM timed out"}'), {
    isJson: true, data: { detail: "LLM timed out" }, detail: "LLM timed out",
  });
});

test("JSON body with a 422 detail list", () => {
  const parsed = parseErrorBody('{"detail": [{"loc": ["body"], "msg": "m", "type": "t"}]}');
  assert.equal(parsed.isJson, true);
  assert.equal(parsed.detail, null);
});

test("plain text, HTML and empty bodies", () => {
  for (const text of ["Invalid host header", "<!DOCTYPE html><html><body>Bad gateway</body></html>",
    "", "   ", null, undefined, "{not json"]) {
    assert.deepEqual(parseErrorBody(text), { isJson: false, data: null, detail: null }, String(text));
  }
});

test("JSON null and numbers parse without a detail", () => {
  assert.deepEqual(parseErrorBody("null"), { isJson: true, data: null, detail: null });
  assert.deepEqual(parseErrorBody("5"), { isJson: true, data: 5, detail: null });
});

// --- checkQuestion -------------------------------------------------------------

test("question length after trimming", () => {
  assert.deepEqual(checkQuestion("  hi \n"), { ok: true, question: "hi", length: 2 });
  assert.equal(checkQuestion("   ").ok, false);
  assert.equal(checkQuestion(null).ok, false);
  assert.equal(checkQuestion("a".repeat(MAX_QUESTION_CHARS)).ok, true);
  assert.equal(checkQuestion("a".repeat(MAX_QUESTION_CHARS + 1)).ok, false);
  assert.equal(checkQuestion("\u{1F600}").length, 1);
});

// --- viewForAnswer -------------------------------------------------------------

const answered = {
  status: "answered",
  answer: "A tree [S1].",
  citations: [
    { source_number: 1, doc_id: "d", filename: "L.pdf", page_number: 4 },
    { source_number: 2, doc_id: "d", filename: "L.pdf", page_number: 4 },
  ],
  sources: [],
  llm_called: true,
  top_k: 5,
  truncated: false,
  thinking_leaked: false,
  timings: { total_seconds: 1.234, load_seconds: 0, prompt_eval_seconds: 0.1, eval_seconds: 1 },
};

test("answered view", () => {
  assert.deepEqual(viewForAnswer(answered), {
    kind: "answered",
    text: "A tree [S1].",
    citations: [{ filename: "L.pdf", page_number: 4 }],
    seconds: 1.234,
    segments: [{ type: "text", text: "A tree" }, { type: "marker", n: 1 }, { type: "text", text: "." }],
  });
});

test("non-answered views carry one text segment", () => {
  const view = viewForAnswer({ ...answered, status: "not_found", answer: "Not here." });
  assert.deepEqual(view.segments, [{ type: "text", text: "Not here." }]);
  const neutral = viewForAnswer({ ...answered, status: "empty", answer: null });
  assert.deepEqual(neutral.segments, [{ type: "text", text: NEUTRAL_MESSAGE }]);
});

test("not_found shows the server message", () => {
  const view = viewForAnswer({ ...answered, status: "not_found", answer: "Not in the docs.",
    citations: [] });
  assert.equal(view.kind, "not_found");
  assert.equal(view.text, "Not in the docs.");
  assert.deepEqual(view.citations, []);
});

test("smalltalk shows the server reply without sources or markers", () => {
  const reply = "Hello! Ask me anything about your documents — every answer comes with the page it came from.";
  const view = viewForAnswer({
    status: "smalltalk",
    answer: reply,
    citations: [],
    sources: [],
    llm_called: false,
    top_k: 5,
    truncated: false,
    thinking_leaked: false,
    timings: { total_seconds: 0.0001, load_seconds: null, prompt_eval_seconds: null, eval_seconds: null },
  });
  assert.deepEqual(view, {
    kind: "smalltalk",
    text: reply,
    citations: [],
    seconds: 0.0001,
    segments: [{ type: "text", text: reply }],
  });
});

test("smalltalk ignores citations and [S#] text even if present", () => {
  const view = viewForAnswer({ ...answered, status: "smalltalk", answer: "Hi [S1]" });
  assert.equal(view.kind, "smalltalk");
  assert.deepEqual(view.citations, []);
  assert.deepEqual(view.segments, [{ type: "text", text: "Hi [S1]" }]);
});

test("smalltalk without a string answer is invalid", () => {
  assert.equal(viewForAnswer({ ...answered, status: "smalltalk", answer: null }).kind, "invalid");
});

test("ungrounded statuses show the neutral message", () => {
  for (const status of ["no_citations", "bad_citations", "empty"]) {
    const view = viewForAnswer({ ...answered, status, answer: null });
    assert.equal(view.kind, "neutral");
    assert.equal(view.text, NEUTRAL_MESSAGE);
    assert.deepEqual(view.citations, []);
  }
});

test("unreadable bodies are invalid", () => {
  for (const body of [null, "x", {}, { status: "weird" }, { status: "answered", answer: null }]) {
    const view = viewForAnswer(body);
    assert.equal(view.kind, "invalid");
    assert.equal(view.text, UNEXPECTED_RESPONSE_MESSAGE);
  }
});

test("missing timings give no seconds", () => {
  assert.equal(viewForAnswer({ ...answered, timings: null }).seconds, null);
  assert.equal(viewForAnswer({ ...answered, timings: { total_seconds: null } }).seconds, null);
});

test("formatSeconds", () => {
  assert.equal(formatSeconds(0.956), "Answered in 0.96 s");
  assert.equal(formatSeconds(null), "");
  assert.equal(formatSeconds(Number.NaN), "");
});
