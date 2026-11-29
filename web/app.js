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
import {
  POLL_GAVE_UP_MESSAGE,
  POLL_INTERVAL_MS,
  POLL_LIMIT_MS,
  REMOTE_NOTE,
  REQUEST_TIMEOUT_MS as ADMIN_TIMEOUT_MS,
  SESSION_ENDED_MESSAGE,
  UPLOAD_TIMEOUT_MS,
  adminErrorMessage,
  chunksForFile,
  documentMetaText,
  documentsView,
  fileOutcomeFromSummary,
  isJobFinished,
  locksPanel,
  outcomeText,
  uploadResultView,
} from "./js/admin.js";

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

// --- admin panel (localhost only; the backend checks X-Admin-Password) ---------------

const adminRemoteNote = document.getElementById("admin-remote-note");
const adminUnlock = document.getElementById("admin-unlock");
const adminPasswordInput = document.getElementById("admin-password");
const adminUnlockButton = document.getElementById("admin-unlock-button");
const adminPanel = document.getElementById("admin-panel");
const adminLock = document.getElementById("admin-lock");
const adminError = document.getElementById("admin-error");
const adminErrorText = document.getElementById("admin-error-text");
const uploadForm = document.getElementById("upload-form");
const uploadFile = document.getElementById("upload-file");
const uploadButton = document.getElementById("upload-button");
const uploadStatus = document.getElementById("upload-status");
const documentsRefresh = document.getElementById("documents-refresh");
const documentsEmpty = document.getElementById("documents-empty");
const documentsList = document.getElementById("documents-list");

// The admin password lives ONLY in this variable: never in storage, cookies, the
// URL, the console, a DOM attribute or a message. null = locked.
let adminPassword = null;
let uploadBusy = false;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function showAdminError(message) {
  adminErrorText.textContent = message;
  adminError.hidden = false;
}

function clearAdminError() {
  adminError.hidden = true;
  adminErrorText.textContent = "";
}

/**
 * One admin request. Returns {status, data} (data = parsed JSON or null);
 * status is "network" or "timeout" when no response arrived.
 */
async function adminRequest(path, { password, method = "GET", body = null, timeout = ADMIN_TIMEOUT_MS }) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(`${apiBase}${path}`, {
      method,
      headers: { "X-Admin-Password": password, Accept: "application/json" },
      body,
      signal: controller.signal,
      credentials: "omit",
      referrerPolicy: "no-referrer",
      cache: "no-store",
    });
    const parsed = parseErrorBody(await response.text());
    return { status: response.status, ok: response.ok, data: parsed.isJson ? parsed.data : null };
  } catch {
    return { status: controller.signal.aborted ? "timeout" : "network", ok: false, data: null };
  } finally {
    clearTimeout(timer);
  }
}

function updateUploadButton() {
  uploadButton.disabled = uploadBusy || adminPassword === null || uploadFile.files.length !== 1;
  uploadButton.textContent = uploadBusy ? "Uploading..." : "Upload";
}

function lockPanel(message = null) {
  adminPassword = null;
  adminPanel.hidden = true;
  adminUnlock.hidden = false;
  documentsList.replaceChildren();
  documentsList.hidden = true;
  documentsEmpty.hidden = true;
  uploadStatus.textContent = "";
  uploadForm.reset();
  updateUploadButton();
  if (message) {
    showAdminError(message);
  } else {
    clearAdminError();
  }
}

function textElement(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

/** One list item: name + status badge, meta line, error line only when present. */
function documentItem(row) {
  const item = document.createElement("li");
  item.className = "doc-item";
  const head = document.createElement("div");
  head.className = "doc-head";
  head.append(textElement("span", "doc-name", row.filename));
  head.append(textElement("span", `badge status-${row.status}`, row.statusLabel));
  item.append(head);
  item.append(textElement("p", "doc-meta", documentMetaText(row)));
  if (row.error) {
    item.append(textElement("p", "doc-error", row.error));
  }
  return item;
}

function renderDocuments(view) {
  documentsList.replaceChildren();
  if (view.kind === "invalid") {
    documentsList.hidden = true;
    documentsEmpty.hidden = true;
    showAdminError(view.message);
    return;
  }
  documentsEmpty.hidden = view.kind !== "empty";
  documentsList.hidden = view.kind !== "rows";
  if (view.kind !== "rows") {
    return;
  }
  documentsList.append(...view.rows.map(documentItem));
}

/** Reload the table; returns the documents view, or null when the request failed. */
async function refreshDocuments() {
  if (adminPassword === null) {
    return null;
  }
  const result = await adminRequest("/documents", { password: adminPassword });
  if (locksPanel(result.status, "documents")) {
    lockPanel(SESSION_ENDED_MESSAGE);
    return null;
  }
  if (!result.ok) {
    showAdminError(adminErrorMessage(result.status, "documents"));
    return null;
  }
  const view = documentsView(result.data);
  renderDocuments(view);
  return view;
}

adminUnlock.addEventListener("submit", async (event) => {
  event.preventDefault();
  const candidate = adminPasswordInput.value;
  adminPasswordInput.value = ""; // cleared after every attempt
  if (candidate === "") {
    showAdminError("Enter the admin password.");
    return;
  }
  clearAdminError();
  adminUnlockButton.disabled = true;
  try {
    const result = await adminRequest("/documents", { password: candidate });
    if (!result.ok) {
      showAdminError(adminErrorMessage(result.status, "unlock"));
      return;
    }
    const view = documentsView(result.data);
    if (view.kind === "invalid") {
      showAdminError(view.message);
      return;
    }
    adminPassword = candidate;
    adminUnlock.hidden = true;
    adminPanel.hidden = false;
    renderDocuments(view);
    updateUploadButton();
  } finally {
    adminUnlockButton.disabled = false;
  }
});

adminLock.addEventListener("click", () => lockPanel());

documentsRefresh.addEventListener("click", async () => {
  clearAdminError();
  documentsRefresh.disabled = true;
  try {
    await refreshDocuments();
  } finally {
    documentsRefresh.disabled = false;
  }
});

uploadFile.addEventListener("change", updateUploadButton);

async function followJob(jobId, filename) {
  const deadline = Date.now() + POLL_LIMIT_MS;
  uploadStatus.textContent = `${filename}: saved, ingesting...`;
  while (Date.now() < deadline) {
    await sleep(POLL_INTERVAL_MS);
    if (adminPassword === null) {
      return; // locked while waiting
    }
    const result = await adminRequest(`/status/${jobId}`, { password: adminPassword });
    if (locksPanel(result.status, "status")) {
      lockPanel(SESSION_ENDED_MESSAGE);
      return;
    }
    if (!result.ok) {
      showAdminError(adminErrorMessage(result.status, "status"));
      return;
    }
    if (isJobFinished(result.data)) {
      const job = result.data !== null && typeof result.data === "object" ? result.data : {};
      const outcome = fileOutcomeFromSummary(job.summary, filename);
      const view = await refreshDocuments();
      if (adminPassword !== null) {
        uploadStatus.textContent = outcomeText(
          outcome, filename, view === null ? null : chunksForFile(view, filename), job.status,
        );
      }
      return;
    }
  }
  uploadStatus.textContent = POLL_GAVE_UP_MESSAGE;
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (uploadBusy || adminPassword === null || uploadFile.files.length !== 1) {
    return;
  }
  const file = uploadFile.files[0];
  const form = new FormData();
  form.append("file", file, file.name);
  clearAdminError();
  uploadBusy = true;
  updateUploadButton();
  uploadStatus.textContent = "Uploading...";
  try {
    const result = await adminRequest("/upload", {
      password: adminPassword, method: "POST", body: form, timeout: UPLOAD_TIMEOUT_MS,
    });
    if (locksPanel(result.status, "upload")) {
      lockPanel(SESSION_ENDED_MESSAGE);
      return;
    }
    if (!result.ok) {
      uploadStatus.textContent = "";
      showAdminError(adminErrorMessage(result.status, "upload"));
      return;
    }
    const view = uploadResultView(result.data);
    if (view.kind === "invalid") {
      uploadStatus.textContent = "";
      showAdminError(view.message);
      return;
    }
    uploadForm.reset();
    if (view.kind === "saved") {
      uploadStatus.textContent = `${view.filename}: ${view.note}`;
      await refreshDocuments();
      return;
    }
    await followJob(view.jobId, view.filename);
  } finally {
    uploadBusy = false;
    updateUploadButton();
  }
});

if (apiBase === "") {
  adminUnlock.hidden = false;
} else {
  adminRemoteNote.textContent = REMOTE_NOTE;
  adminRemoteNote.hidden = false;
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
