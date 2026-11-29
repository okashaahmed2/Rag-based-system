// Phase 13 Step B1 helpers. Run: node --test "web/tests/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  appendTranscript,
  getSpeechRecognition,
  keyAction,
  speechErrorMessage,
  splitAnswerWithMarkers,
} from "../js/api.js";

// --- keyAction -----------------------------------------------------------------

test("Enter submits when idle", () => {
  assert.equal(keyAction({ key: "Enter" }), "submit");
  assert.equal(keyAction({ key: "Enter", shiftKey: false, isComposing: false, busy: false }), "submit");
});

test("Shift+Enter inserts a new line, also while busy", () => {
  assert.equal(keyAction({ key: "Enter", shiftKey: true }), "newline");
  assert.equal(keyAction({ key: "Enter", shiftKey: true, busy: true }), "newline");
});

test("Enter while busy is ignored", () => {
  assert.equal(keyAction({ key: "Enter", busy: true }), "ignore");
});

test("Enter during IME composition is ignored (with or without Shift)", () => {
  assert.equal(keyAction({ key: "Enter", isComposing: true }), "ignore");
  assert.equal(keyAction({ key: "Enter", isComposing: true, shiftKey: true }), "ignore");
  assert.equal(keyAction({ key: "Enter", isComposing: true, busy: true }), "ignore");
});

test("other keys are ignored", () => {
  for (const key of ["a", "Tab", "Escape", "NumpadEnter", " ", "enter"]) {
    assert.equal(keyAction({ key }), "ignore", key);
  }
});

// --- speechErrorMessage --------------------------------------------------------

test("permission errors share one message", () => {
  const message = speechErrorMessage("not-allowed");
  assert.match(message, /permission/i);
  assert.equal(speechErrorMessage("service-not-allowed"), message);
});

test("each other code has its own message", () => {
  assert.match(speechErrorMessage("no-speech"), /No speech/);
  assert.match(speechErrorMessage("audio-capture"), /No microphone/);
  assert.match(speechErrorMessage("network"), /voice service/);
});

test("aborted is silent", () => {
  assert.equal(speechErrorMessage("aborted"), null);
});

test("unknown codes get a generic message", () => {
  for (const code of ["language-not-supported", "bad-grammar", "", undefined, null, 5]) {
    assert.equal(speechErrorMessage(code), "Voice input stopped because of an error.", String(code));
  }
});

// --- getSpeechRecognition / appendTranscript -----------------------------------

test("speech recognition detection", () => {
  function Standard() {}
  function Prefixed() {}
  assert.equal(getSpeechRecognition({ SpeechRecognition: Standard, webkitSpeechRecognition: Prefixed }), Standard);
  assert.equal(getSpeechRecognition({ webkitSpeechRecognition: Prefixed }), Prefixed);
  assert.equal(getSpeechRecognition({}), null);
  assert.equal(getSpeechRecognition({ SpeechRecognition: "nope" }), null);
  assert.equal(getSpeechRecognition(null), null);
  assert.equal(getSpeechRecognition(undefined), null);
});

test("transcript appends with one space and never replaces", () => {
  assert.equal(appendTranscript("", "what is knn"), "what is knn");
  assert.equal(appendTranscript("   ", " what is knn "), "what is knn");
  assert.equal(appendTranscript("Explain", "decision trees"), "Explain decision trees");
  assert.equal(appendTranscript("Explain  \n", "trees"), "Explain trees");
  assert.equal(appendTranscript("Keep me", ""), "Keep me");
  assert.equal(appendTranscript("Keep me", undefined), "Keep me");
});

// --- splitAnswerWithMarkers ----------------------------------------------------

const cite = (source_number, filename, page_number) => ({
  source_number, doc_id: "d", filename, page_number,
});
const T = (text) => ({ type: "text", text });
const M = (n) => ({ type: "marker", n });

test("several markers map to numbered positions", () => {
  const citations = [cite(1, "a.pdf", 4), cite(3, "b.pdf", 2)];
  assert.deepEqual(
    splitAnswerWithMarkers("First [S1]. Second [S3].", citations),
    [T("First"), M(1), T(". Second"), M(2), T(".")],
  );
});

test("a repeated source keeps its number", () => {
  const citations = [cite(1, "a.pdf", 4), cite(2, "b.pdf", 2)];
  assert.deepEqual(
    splitAnswerWithMarkers("One [S2]. Two [S1]. Three [S2].", citations),
    [T("One"), M(2), T(". Two"), M(1), T(". Three"), M(2), T(".")],
  );
});

test("two S numbers on the same file and page share one number", () => {
  const citations = [cite(1, "L.pdf", 4), cite(2, "L.pdf", 4), cite(3, "L.pdf", 5)];
  assert.deepEqual(
    splitAnswerWithMarkers("A [S1]. B [S2]. C [S3].", citations),
    [T("A"), M(1), T(". B"), M(1), T(". C"), M(2), T(".")],
  );
});

test("adjacent markers on the same position collapse", () => {
  const citations = [cite(1, "L.pdf", 4), cite(2, "L.pdf", 4), cite(3, "M.pdf", 1)];
  assert.deepEqual(splitAnswerWithMarkers("Fact [S1][S2]", citations), [T("Fact"), M(1)]);
  assert.deepEqual(splitAnswerWithMarkers("Fact [S1] [S1]", citations), [T("Fact"), M(1)]);
  assert.deepEqual(splitAnswerWithMarkers("Fact [S1][S3]", citations), [T("Fact"), M(1), M(2)]);
  assert.deepEqual(splitAnswerWithMarkers("Fact [S1, S3]", citations), [T("Fact"), M(1), M(2)]);
});

test("unknown S numbers are dropped", () => {
  const citations = [cite(1, "a.pdf", 4)];
  assert.deepEqual(splitAnswerWithMarkers("X [S9] y [S1].", citations), [T("X y"), M(1), T(".")]);
  assert.deepEqual(splitAnswerWithMarkers("Only [S7].", citations), [T("Only.")]);
  assert.deepEqual(splitAnswerWithMarkers("Only [S1].", []), [T("Only.")]);
  assert.deepEqual(splitAnswerWithMarkers("Only [S1].", null), [T("Only.")]);
});

test("no markers gives one text segment", () => {
  assert.deepEqual(splitAnswerWithMarkers("Plain answer.", [cite(1, "a.pdf", 1)]), [T("Plain answer.")]);
  assert.deepEqual(splitAnswerWithMarkers("Paper [12] says (S1) S1.", [cite(1, "a.pdf", 1)]),
    [T("Paper [12] says (S1) S1.")]);
});

test("marker at the start and at the end", () => {
  const citations = [cite(1, "a.pdf", 1), cite(2, "b.pdf", 2)];
  assert.deepEqual(splitAnswerWithMarkers("[S1] Starts here.", citations), [M(1), T(" Starts here.")]);
  assert.deepEqual(splitAnswerWithMarkers("Ends here [S2]", citations), [T("Ends here"), M(2)]);
  assert.deepEqual(splitAnswerWithMarkers("[S2]", citations), [M(2)]);
});

test("citation forms the server accepts", () => {
  const citations = [cite(1, "a.pdf", 1), cite(3, "c.pdf", 3)];
  assert.deepEqual(splitAnswerWithMarkers("a [s1] b [ S3 ] c [S1,S3]", citations),
    [T("a"), M(1), T(" b"), M(2), T(" c"), M(1), M(2)]);
});

test("empty or non-string answers give no segments", () => {
  assert.deepEqual(splitAnswerWithMarkers("", []), []);
  assert.deepEqual(splitAnswerWithMarkers(null, []), []);
});

test("the numbering matches dedupeCitations order (Sources list)", () => {
  // Server citations come in source-number order; positions follow first appearance there.
  const citations = [cite(2, "z.pdf", 9), cite(4, "a.pdf", 1)];
  assert.deepEqual(splitAnswerWithMarkers("Q [S4] then [S2]", citations), [T("Q"), M(2), T(" then"), M(1)]);
});
