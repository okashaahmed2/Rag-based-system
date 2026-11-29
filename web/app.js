// Query panel. Every server value is shown with textContent / createElement only.
import { DEFAULT_API_BASE } from "./config.js";
import {
  MAX_QUESTION_CHARS,
  NOT_CONFIGURED_MESSAGE,
  REQUEST_TIMEOUT_MS,
  UNEXPECTED_RESPONSE_MESSAGE,
  checkQuestion,
  citationLabel,
  formatSeconds,
  messageForStatus,
  parseErrorBody,
  resolveApiBase,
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

let busy = false;

function updateControls() {
  const { ok, length } = checkQuestion(textarea.value);
  charCount.textContent = `${length} / ${MAX_QUESTION_CHARS}`;
  charCount.classList.toggle("over", length > MAX_QUESTION_CHARS);
  askButton.disabled = busy || apiBase === null || !ok;
  askButton.textContent = busy ? "Thinking..." : "Ask";
}

function clearOutput() {
  result.hidden = true;
  result.classList.remove("answered", "not-found", "neutral");
  resultText.textContent = "";
  citationsList.replaceChildren();
  citationsBlock.hidden = true;
  resultTiming.textContent = "";
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function showError(message) {
  clearOutput();
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function showView(view) {
  if (view.kind === "invalid") {
    showError(view.text);
    return;
  }
  clearOutput();
  result.classList.add(view.kind === "not_found" ? "not-found" : view.kind);
  resultText.textContent = view.text;
  for (const citation of view.citations) {
    const item = document.createElement("li");
    item.textContent = citationLabel(citation);
    citationsList.append(item);
  }
  citationsBlock.hidden = view.citations.length === 0;
  resultTiming.textContent = formatSeconds(view.seconds);
  result.hidden = false;
}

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
  } catch (error) {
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

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const { ok, question } = checkQuestion(textarea.value);
  if (busy || apiBase === null || !ok) {
    return;
  }
  busy = true;
  updateControls();
  try {
    await ask(question);
  } finally {
    busy = false;
    updateControls();
  }
});

textarea.addEventListener("input", updateControls);

if (apiBase === null) {
  backendStatus.textContent = NOT_CONFIGURED_MESSAGE;
  backendStatus.classList.add("warn");
} else if (apiBase === "") {
  backendStatus.textContent = "Connected to this computer";
} else {
  backendStatus.textContent = "Connected through a tunnel";
}
updateControls();
