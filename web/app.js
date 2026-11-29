// Query panel. Every server value is shown with textContent / createElement only.
import { DEFAULT_API_BASE } from "./config.js";
import {
  MAX_QUESTION_CHARS,
  NOT_CONFIGURED_MESSAGE,
  REQUEST_TIMEOUT_MS,
  UNEXPECTED_RESPONSE_MESSAGE,
  appendTranscript,
  checkQuestion,
  citationLabel,
  formatSeconds,
  getSpeechRecognition,
  keyAction,
  messageForStatus,
  parseErrorBody,
  resolveApiBase,
  speechErrorMessage,
  viewForAnswer,
} from "./js/api.js";

const apiBase = resolveApiBase(window.location.href, DEFAULT_API_BASE);

const form = document.getElementById("query-form");
const textarea = document.getElementById("question");
const askButton = document.getElementById("ask-button");
const charCount = document.getElementById("char-count");
const backendStatus = document.getElementById("backend-status");
const result = document.getElementById("result");
const resultText = document.getElementById("result-text");
const citationsBlock = document.getElementById("citations-block");
const citationsList = document.getElementById("citations-list");
const resultTiming = document.getElementById("result-timing");
const errorBox = document.getElementById("error");
const errorText = document.getElementById("error-text");
const micButton = document.getElementById("mic-button");
const voiceNote = document.getElementById("voice-note");
const voiceMessage = document.getElementById("voice-message");

let busy = false;

// --- controls --------------------------------------------------------------------

function updateControls() {
  const { ok, length } = checkQuestion(textarea.value);
  charCount.textContent = `${length} / ${MAX_QUESTION_CHARS}`;
  charCount.classList.toggle("over", length > MAX_QUESTION_CHARS);
  askButton.disabled = busy || apiBase === null || !ok;
  askButton.textContent = busy ? "Thinking..." : "Ask";
  form.setAttribute("aria-busy", busy ? "true" : "false");
}

// --- output ----------------------------------------------------------------------

function clearOutput() {
  result.hidden = true;
  result.classList.remove("answered", "not-found", "neutral", "smalltalk");
  resultText.replaceChildren();
  citationsList.replaceChildren();
  citationsBlock.hidden = true;
  resultTiming.textContent = "";
  errorBox.hidden = true;
  errorText.textContent = "";
}

function showError(message) {
  clearOutput();
  errorText.textContent = message;
  errorBox.hidden = false;
}

function renderSegments(segments) {
  const nodes = [];
  for (const segment of segments) {
    if (segment.type === "marker") {
      const badge = document.createElement("sup");
      badge.className = "marker";
      badge.textContent = String(segment.n);
      badge.setAttribute("aria-label", `source ${segment.n}`);
      nodes.push(badge);
    } else {
      nodes.push(document.createTextNode(segment.text));
    }
  }
  resultText.replaceChildren(...nodes);
}

function showView(view) {
  if (view.kind === "invalid") {
    showError(view.text);
    return;
  }
  clearOutput();
  result.classList.add(view.kind === "not_found" ? "not-found" : view.kind);
  renderSegments(view.segments);
  for (const citation of view.citations) {
    const item = document.createElement("li");
    item.textContent = citationLabel(citation);
    citationsList.append(item);
  }
  citationsBlock.hidden = view.citations.length === 0;
  resultTiming.textContent = formatSeconds(view.seconds);
  result.hidden = false;
}

// --- request ---------------------------------------------------------------------

async function ask(question) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let response;
  let text;
  try {
    response = await fetch(`${apiBase}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    text = await response.text();
  } catch {
    showError(messageForStatus(controller.signal.aborted ? "timeout" : "network"));
    return;
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) {
    showError(messageForStatus(response.status));
    return;
  }
  const parsed = parseErrorBody(text);
  if (!parsed.isJson) {
    showError(UNEXPECTED_RESPONSE_MESSAGE);
    return;
  }
  showView(viewForAnswer(parsed.data));
}

async function submitQuestion() {
  const { ok, question } = checkQuestion(textarea.value);
  if (busy || apiBase === null || !ok) {
    return;
  }
  stopListening();
  busy = true;
  updateControls();
  try {
    await ask(question);
  } finally {
    busy = false;
    updateControls();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion();
});

textarea.addEventListener("keydown", (event) => {
  // keyCode 229: Safari reports IME input this way without isComposing.
  const isComposing = event.isComposing || event.keyCode === 229;
  const action = keyAction({ key: event.key, shiftKey: event.shiftKey, isComposing, busy });
  if (action === "submit") {
    event.preventDefault();
    submitQuestion();
  } else if (action === "ignore" && event.key === "Enter" && !isComposing) {
    event.preventDefault(); // Enter while a request runs: no send, no new line
  }
});

textarea.addEventListener("input", updateControls);

// --- voice input -----------------------------------------------------------------

const Recognition = getSpeechRecognition(window);
let recognition = null;

function showVoiceMessage(message) {
  voiceMessage.textContent = message ?? "";
  voiceMessage.hidden = !message;
}

function setListening(listening) {
  micButton.setAttribute("aria-pressed", listening ? "true" : "false");
  const label = listening ? "Stop listening" : "Start voice input";
  micButton.setAttribute("aria-label", label);
  micButton.title = label;
}

function stopListening() {
  if (recognition !== null) {
    recognition.stop();
  }
}

function startListening() {
  const session = new Recognition();
  session.lang = "en-US";
  session.interimResults = true;
  session.continuous = false;
  session.maxAlternatives = 1;
  const before = textarea.value;

  session.onresult = (event) => {
    let spoken = "";
    for (let i = 0; i < event.results.length; i += 1) {
      spoken += event.results[i][0].transcript;
    }
    textarea.value = appendTranscript(before, spoken);
    updateControls();
  };
  session.onerror = (event) => {
    showVoiceMessage(speechErrorMessage(event.error));
  };
  session.onend = () => {
    if (recognition === session) {
      recognition = null;
    }
    setListening(false);
  };

  showVoiceMessage(null);
  try {
    session.start();
  } catch {
    showVoiceMessage(speechErrorMessage("unknown"));
    return;
  }
  recognition = session;
  setListening(true);
}

if (Recognition !== null) {
  micButton.hidden = false;
  voiceNote.hidden = false;
  micButton.addEventListener("click", () => {
    if (recognition !== null) {
      stopListening();
    } else {
      startListening();
    }
  });
}

// --- start -----------------------------------------------------------------------

if (apiBase === null) {
  backendStatus.textContent = NOT_CONFIGURED_MESSAGE;
  backendStatus.classList.add("warn");
} else if (apiBase === "") {
  backendStatus.textContent = "Connected to this computer";
} else {
  backendStatus.textContent = "Connected through a tunnel";
}
updateControls();
