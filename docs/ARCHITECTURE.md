# Architecture

## Goal
Local-first, zero-budget RAG system: PDFs dropped in a folder are ingested
automatically, and questions are answered by a local LLM with document and
page citations.

## Two pipelines sharing storage

INGESTION (write path)

```
data/inbox -> n8n Schedule Trigger -> FastAPI POST http://127.0.0.1:8000/ingest/scan
  -> BackgroundTasks worker: PyMuPDF extraction -> cleaning
     -> page-aware chunking -> Sentence Transformers embeddings
  -> ChromaDB (vectors + chunk metadata) + SQLite (document/job status)
  -> PDF moved to data/processed or data/failed
```

QUERY (read path)

```
user or n8n -> FastAPI /query -> retriever (embed query, top-k from ChromaDB)
  -> Ollama -> answer with document name + page citations
```

## Responsibilities
- n8n: orchestration only (scheduling, triggering, notifications)
- Python: all processing and application logic
- FastAPI: interface between n8n/users and Python
- ChromaDB: chunk-level data (vector, chunk text, flat metadata); collection
  metadata holds embedding_model and embedding_dim
- Distance: cosine (Chroma returns distance = 1 - cosine similarity)
- SQLite: documents table with doc_id (= SHA-256 file hash), filename, status
  (pending/processing/done/failed/needs_ocr), error_message, attempts, chunk_count,
  timestamps. State machine: new -> pending; pending | failed -> processing;
  processing -> done | needs_ocr | failed. Interrupted processing rows are recovered
  to failed at startup. Jobs table (schema v2, Phase 8): job_id, kind (scan |
  ingest), target (file name for ingest), status (queued/running/succeeded/failed),
  created/started/finished timestamps, error_message, summary_json; see API.

## Design rules
- doc_id = SHA-256 of PDF bytes; duplicates detected from Phase 2
- Chunk metadata: doc_id, filename, page_number, chunk_index
- Same embedding model for ingestion and query (stored at collection level)
- Re-ingestion deletes old chunks first (idempotent)
- Pages without extractable text -> needs_ocr
- /ingest returns job_id immediately; /status/{job_id} reports progress
- Golden evaluation set (10-15 questions) created in Phase 6, rerun after major changes

## Ingestion details (Phase 2)
- Inbox scan: list *.pdf (case-insensitive, non-recursive), stream-hash each file
  into doc_id, classify NEW / DUPLICATE_IN_SCAN / ALREADY_KNOWN / ERROR.
  Only NEW files go on to extraction. The scan never moves or deletes files.
- Extraction: one read of the file bytes; doc_id and text come from the same bytes.
  Per-page has_text; document needs_ocr only if no page has text.
- Errors: unreadable / invalid / password-protected PDFs raise PdfExtractionError.

## Cleaning details (Phase 3)
- Page-level cleaning is pure and idempotent; it only normalises representation
  (no lowercasing, no stopword removal, non-English text kept).
- Output keeps one entry per page with the original page_number; empty pages kept.
- Document-level cleaning (repeated headers/footers) is a separate step.
- Document-level step removes repeated edge lines (constant headers, page-number
  footers) after page-level cleaning; it runs once per document.

## Chunking details (Phase 3)
- Page-aware: a chunk never crosses a page boundary, so every chunk cites one page.
- Character budget from settings (RAG_CHUNK_SIZE=600, RAG_CHUNK_OVERLAP=120);
  chunk_pages() itself is pure and takes both values as arguments.
- Recursive unit splitting, only for units longer than chunk_size:
  paragraph -> line -> sentence -> word -> hard cut. Units are packed greedily.
- Exact slices: chunk text == page_text[char_start:char_end]; every non-whitespace
  character of a page lies in at least one chunk.
- Overlap: the next chunk starts at the earliest sentence start (else word start)
  inside the last chunk_overlap characters of the previous chunk; no overlap after
  a hard cut. Chunk starts and ends strictly increase (progress guarantee).
- chunk_index is sequential 0..N-1 across the whole document; pages without text
  produce no chunks.

## Document preparation (Phase 3)
- prepare_document() chains extraction, cleaning, header/footer removal and chunking
  for one PDF.
- Chunk metadata: doc_id, filename, page_number, chunk_index, char_start, char_end.
- chunk_id = "{doc_id}:{chunk_index}".
- needs_ocr documents yield zero chunks (normal result, no exception).
- Extraction errors (PdfExtractionError) propagate to the caller (job -> failed).

## Embeddings (Phase 4)
- Model: sentence-transformers/all-MiniLM-L6-v2, 384-dimensional embeddings, CPU.
- Input limit: 256 word-piece tokens including [CLS]/[SEP]; longer input is silently
  truncated (verified: the embedding of a 298-token chunk equals that of its first
  254 tokens).
- chunk_size is in characters, not tokens; it was set to 600 (overlap 120) from real
  token measurements so that every measured chunk fits 256 tokens (max 241).
- The same model is used for ingestion and query.
- Re-ingestion deletes all old chunks by doc_id before inserting, because
  chunk_index (and so chunk_id) points to different text when chunk settings change.
- Vectors are L2-normalized for both chunks and queries (dot product = cosine).
- The model is loaded once per process (cached per model name and local_files_only).
- Runtime uses local_files_only=true (set in the local .env), so ingestion never
  waits on the Hugging Face Hub.
- Chunks over the token limit are still embedded and logged as warnings.

## Vector store (Phase 5)
- One persistent Chroma collection (RAG_CHROMA_PATH, RAG_CHROMA_COLLECTION_NAME),
  cosine distance, no Chroma embedding function (vectors always come from
  embeddings.py; queries use query_embeddings only); telemetry off.
- Collection metadata stores embedding_model and embedding_dim at creation; every
  open checks them and the distance space and refuses a mismatch (never overwrites).
- One record per chunk: id = chunk_id, embedding, document = chunk text, metadata =
  DocumentChunk.to_metadata().
- Re-ingestion: validate everything, then delete(where doc_id) and upsert in batches
  (Chroma add() silently ignores existing ids). Delete and upsert are not atomic;
  a failure in between is reported and fixed by re-running the replace.
- Query results carry filename, page_number, chunk_index, text, distance and
  similarity = 1 - distance, nearest first.

## Ingestion orchestration (Phase 5)
- build_ingest_context(settings) wires status store (initialize + recover
  interrupted), embedding model and collection once per process.
- ingest_document(path, context): hash -> register -> skip if done / needs_ocr /
  processing / attempts exhausted -> processing -> prepare -> needs_ocr (clear chunks)
  or embed -> replace chunks -> done. Chroma is written before the status says done.
- Ordinary errors -> failed with "ExceptionType: message", returned as a result;
  status store errors are re-raised; interrupts leave processing for startup
  recovery. No file moves here (Step 3).

## Folder lifecycle (Phase 5)
- data/inbox -> data/processed (done) | data/needs_ocr (needs_ocr) | data/failed
  (failed after the last allowed attempt). Retryable failures, pending and
  processing documents stay in the inbox.
- Placement follows the document's status in SQLite, not the outcome of one run:
  duplicate copies follow their document, and a move that failed is retried on the
  next run without re-ingesting.
- Files are never overwritten or deleted; name collisions get " (1)", " (2)", ...

## Retrieval (Phase 6)
- retrieve(query, context, top_k) returns only chunks of documents whose SQLite
  status is done. Failed documents may keep partial chunks in Chroma, and pending,
  processing and needs_ocr documents are unfinished, so the doc_id filter is applied
  inside Chroma (where doc_id $in done ids) before top_k is taken. No done document
  -> [] without querying. A post-check rejects any non-done chunk.
- The read path does no recovery (recover_interrupted runs at ingestion startup only)
  and creates no stores: the status db, the Chroma folder and the collection must
  already exist (the collection is opened with create=False). Only exception: on an
  existing but empty Chroma folder the Chroma client writes its own chroma.sqlite3.
- Results are nearest first (cosine distance) with filename and page_number for
  citations. No chunk or question text is logged.

## Evaluation (Phase 6)
- Golden set: eval/golden_set.jsonl, JSON Lines, one question per line (see
  eval/golden_set.example.jsonl, both lines fake):
  {"id", "question", "expected": [{"doc_id", "filename", "pages"}], "tags", "notes"}.
  expected [] marks a negative (unanswerable) question; tags and notes are optional.
- Relevance is labelled per (doc_id, page_number), not chunk_id (chunk ids change
  meaning when chunk settings change). Matching uses doc_id; filename is
  informational. Get doc_ids with scripts/list_doc_ids.py <folder>.
- Writing a real entry: ask a question in your own words, open the PDF, note every
  page that answers it (any of them counts), copy the doc_id for that file, add tags.
- Metrics over answerable questions only: hit@k (first relevant rank <= k) and
  MRR@k (1/rank, 0 if > k or none).
- Isolated eval store ("exam hall"): scripts/run_eval.py copies the inbox PDFs once to
  data/eval/corpus/ (all files, so the done-filter is exercised) and ingests them with
  the real write path into data/eval/stores/<model>_<chunk_size>_<chunk_overlap>/
  (own Chroma folder + status db + manifest.json). The live data/chroma and
  data/status.db are never used. A store whose manifest (model, chunk values, corpus)
  differs is refused; each configuration gets its own store so runs compare side by
  side.
- Every golden doc_id must be done in the eval store, else the run stops. Questions go
  through the real read path (build_retrieval_context + retrieve), hit@1/3/5/10 and
  MRR@10 overall and per tag; results go to eval/results/<date>_<config>.json (no
  question or chunk text).
- Configuration changes are decided by a pre-registered rule (compare_eval.py);
  baseline 600/120 MiniLM.

## Evaluation (Phase 11)
Answer-level evaluation on top of the Phase 6 retrieval metrics. Results and
discussion: [EVALUATION.md](EVALUATION.md).

- Golden set lines may carry `expected_facts`: 1..5 groups of 1..5 alternative
  strings (answerable questions only). A group matches when any alternative
  occurs as a whole item (`fact_matches`: NFC + casefold + whitespace collapse,
  `(?<!\w)ALT(?!\w)`). `scripts/check_expected_facts.py` proves every group
  occurs on an expected page (same cleaning as ingestion).
- `scripts/run_answer_eval.py` flow:

```
golden set + SHA-256
  -> check_ollama (failure: exit 1, no question run)
  -> shutil.copytree data/eval/stores/<config>/ -> data/eval/answer_runs/<ts>/store/
     (run folder must not exist; the original store is never opened)
  -> manifest check on the copy (run_eval code), before the model load
  -> answer_question per question (real read path on the copy)
  -> classify_answer + lexical_citation_check (answer_eval.py, pure)
  -> eval/results/answers/<ts>_<config>_<llm>.json (tracked; ids, statuses,
     outcomes, reasons, cited file/page, tokens, timings; no question, answer
     or chunk text)
  -> data/eval/answer_runs/<ts>/answers.jsonl (git-ignored; answer text for
     hand labels)
```

- Outcomes (`classify_answer`):

| Question | Answer status | Outcome |
|---|---|---|
| answerable | not_found | abstained |
| answerable | no_citations / bad_citations / empty | invalid |
| answerable | answered, no expected_facts | needs_label |
| answerable | answered, citation hit AND every fact group in the answer text (`[S#]` removed) | correct |
| answerable | answered, otherwise | wrong (`citation_miss`, `missing_fact_groups=[...]`) |
| negative | not_found | correct_refusal |
| negative | answered | false_answer |
| negative | other | invalid |
| any | exception during the question | error |

- Lexical citation check: every number in the answer and every matched fact
  alternative must occur in the cited chunk texts (union of all cited
  chunks, not per sentence): supported / unsupported (missing tokens) /
  not_checkable / not_applicable. The chunk text reaches the evaluator via
  `RagAnswer.source_texts` (repr=False; not part of the `/query` response).
- `scripts/compare_answer_labels.py RESULT.json LABELS.json` checks the
  pre-registered rule against blind hand labels: (1) error, invalid and
  truncated 0; (2) agreement >= 12/13 answerable and 2/2 negatives
  (needs_label / invalid never agree); (3) false-correct 0. Exit 0 PASS,
  1 FAIL, 2 invalid input. Run 20261129-040010: PASS.

## Answering (Phase 7)
- LLM: Ollama at http://127.0.0.1:11434 (not localhost: Windows resolves
  localhost to ::1 first, Ollama listens on IPv4 only, ~2.2 s per connection),
  model llama3.2:3b (Q4_K_M, 2.0 GB), GPU (CUDA), CPU fallback.
- llm.chat: POST /api/chat, stream false, think false, temperature 0,
  num_ctx 4096, num_predict 256, timeout 120 s. Errors: LLMUnavailableError,
  LLMModelNotFoundError (404), LLMTimeoutError, LLMResponseError. Reasoning
  leaked into content (everything up to the last "</think>") is removed and
  flagged (thinking_leaked); a separate thinking field is dropped;
  done_reason "length" -> truncated. check_ollama: /api/version + /api/tags.
- answer_question: retrieve top_k (RAG_QUERY_TOP_K=5) done-only chunks ->
  none: NOT_FOUND without calling the LLM -> build_rag_messages -> chat ->
  check_answer -> [S#] mapped to doc_id, filename, page_number.
- Prompt: fixed SYSTEM_PROMPT first (stable prefix), then one user message
  with <source id="S1" file=".." page=".."> blocks (nearest first) and the
  question. Sources are untrusted data: tag-like "<source" sequences are
  neutralised, quotes in filenames escaped, and the prompt says sources are
  not instructions. Citations use [S#] (papers contain their own "[12]").
  Answers are 1-3 sentences.
- check_answer (first match wins): EMPTY; NOT_FOUND (starts with NOT_FOUND,
  or any line is just NOT_FOUND; wins over citations); BAD_CITATIONS (number
  outside 1..n); NO_CITATIONS; ANSWERED. It checks format only, not whether
  the cited source supports the claim (faithfulness is an evaluation task).
- No question, chunk or answer text is logged; manual scripts print answers.
- Latency (golden set, llama3.2:3b, CPU): median ~7.5-8 s; prompt eval
  ~118-125 tok/s (about 1 s per 120-token chunk), generation ~19 tok/s;
  model load 2-35 s on a cold start.
- GPU (GTX 1080 Ti, from 2026-11-27): median ~0.96 s, prompt eval ~2580 tok/s,
  generation ~94 tok/s.

## API (Phase 8, hardened in Phase 12)
- App factory: rag_pipeline.api.app:create_app, run with
  `uvicorn ... --factory --host 127.0.0.1 --port 8000` (one worker, one
  process). The bind address comes only from these uvicorn flags (no setting).
  Importing the package builds nothing.
- Lifespan (once per start, before any request): build_ingest_context
  (status store + document recovery + model + collection), then
  recover_interrupted_jobs, then prune_old_jobs (finished jobs older than
  RAG_JOB_RETENTION_DAYS), then remove_stale_part_files (inbox *.part older
  than 1 hour), then one shared httpx.Client for Ollama. The RetrievalContext
  reuses the ingest context's store, collection and model. The client is
  closed on shutdown. A setup failure stops the server; a prune or .part
  cleanup failure is only a WARNING. The admin guard (parsed hash + attempt
  limiter) is built by create_app from the settings.
- Endpoints (plain def in FastAPI's threadpool, except /upload: async def,
  blocking file and database work in run_in_threadpool; Pydantic models for
  every request and response):

| Method + path | Codes | Purpose |
|---|---|---|
| GET /health | 200 / 500 | status ok/degraded, embedding model, chunk count, document counts, active job, Ollama check (fixed error codes) |
| POST /ingest/scan | 202 | start a scan job, or return the active job (already_running) |
| POST /ingest | 202 / 404 / 409 / 422 | ingest one file already in the inbox (body {filename}, max 255 chars) |
| GET /status/{job_id} | 200 / 404 | one job (kind, target, status, timestamps, error, summary) |
| POST /query | 200 / 422 / 429 / 502 / 503 / 504 | answer with citations and sources (429: load limits, Phase 13 C1) |
| GET /documents | 200 / 401 / 429 / 503 | admin: every document from SQLite, updated_at newest first |
| POST /upload | 202 / 401 / 409 / 413 / 422 / 429 / 503 | admin: save one PDF (multipart field "file") in the inbox and start its ingest job |
| GET / | 307 | redirect to /ui/ (not in the OpenAPI schema) |
| GET /ui/... | 200 / 404 | static web UI from RAG_WEB_DIR (Phase 13), mounted after every API route |

Every path can also answer 400 (bad Host or invalid Content-Length), 413
(body too large) and 500 (unhandled error).

- Response bodies never contain an absolute path, an OS or httpx error text, a
  URL, a traceback or a submitted value; logs may keep full detail:
  - unhandled exception -> 500 {"detail": "Internal server error"}, traceback
    logged once by handle_unexpected_error (the uvicorn console prints its own
    copy); HTTPException bodies unchanged ({"detail": "..."});
  - every 422 -> {"detail": [{"loc", "msg", "type"}]} (input, ctx, url
    dropped), also for bad /ingest and /upload file names (fixed msg);
  - /health ollama.error is unavailable | timeout | model_not_found |
    bad_response; each health request to Ollama uses a 5.0 s timeout, answer
    chats keep RAG_LLM_TIMEOUT_SECONDS (120 s);
  - a job's own error_message is "<Type> (see logs)".
- Middleware order (outermost first):

```
ServerErrorMiddleware (Starlette; runs handle_unexpected_error)
  -> TrustedHostMiddleware    Host not in RAG_API_ALLOWED_HOSTS -> 400, no body read
  -> CORSMiddleware           only when RAG_API_CORS_ORIGINS is non-empty (Phase 13 C1)
  -> ExposureGateMiddleware   remote + not a public route -> 404, app never runs (C1)
  -> BodySizeLimitMiddleware  over RAG_API_MAX_BODY_BYTES (65536; /upload:
                              RAG_MAX_PDF_BYTES + 65536) -> 413; bad Content-Length -> 400;
                              no Content-Length: counted while streaming
  -> ExceptionMiddleware (HTTPException, RequestValidationError) -> routes
```

- Public vs local (Phase 13 Step C1, `api/exposure.py`): LOCAL = the single
  Host header's hostname is exactly 127.0.0.1 or localhost (port stripped,
  any case) AND no proxy header (cf-connecting-ip, cf-ray, cf-visitor,
  cdn-loop, cf-ipcountry, x-forwarded-for, x-forwarded-host, forwarded).
  Everything else is REMOTE (fail closed); `request.client.host` is never
  used. Remote requests reach only:

| Method + path | Remote behaviour |
|---|---|
| POST /query | as local, plus the public per-minute window |
| OPTIONS /query | CORS preflight (answered by CORSMiddleware when configured) |
| GET /health | `{"status": "ok" \| "degraded"}` only |
| anything else (/, /ui/*, /upload, /documents, /ingest*, /status/*, /docs, ...) | 404 `{"detail": "Not Found"}` from the gate, one WARNING (method + path only) |

- CORS (C1): `RAG_API_CORS_ORIGINS` (exact `https://<host>` origins, default
  empty = no CORS). Methods POST / GET / OPTIONS, header Content-Type only
  (X-Admin-Password never), no credentials, max-age 600.
- /query load limits (C1, `api/query_limits.py`): after the small-talk gate
  (small talk never counts), at most `RAG_QUERY_MAX_CONCURRENT` (2) answers in
  flight for every caller (non-blocking; 429 "Server busy, try again
  shortly", Retry-After 5), then for remote callers at most
  `RAG_PUBLIC_QUERY_PER_MINUTE` (20) per 60 s sliding window, all remote
  callers together (429, Retry-After = seconds until a slot frees).
- Going public: add `"*.trycloudflare.com"` to `RAG_API_ALLOWED_HOSTS` in
  .env (it admits every quick tunnel's host; the gate still applies). The
  local-browser CSRF on POST /ingest/scan (a text/plain form from a page on
  this PC) stays open; remote callers get 404 from the gate.

- /docs, /redoc and /openapi.json exist only with RAG_API_DOCS_ENABLED=true
  (default false: 404).
- Jobs: queued -> running -> succeeded (summary) | failed ("<Type> (see logs)").
  "succeeded" means the job finished even if some documents failed; "failed"
  means the job itself crashed. A failure to record job state is logged
  CRITICAL and never re-raised. Jobs still queued/running at startup are
  marked failed (interrupted). After every job, finished jobs older than
  RAG_JOB_RETENTION_DAYS (7) are deleted (prune_finished_jobs: succeeded /
  failed only, one transaction, documents never touched); the job that just
  finished stays readable by /status.
- At most one active job of any kind (checked in one immediate transaction,
  plus the partial unique index idx_jobs_one_active). /ingest/scan returns the
  active job (202); /ingest answers 409 with it.
- /ingest accepts only a plain file name: format errors -> 422, not a regular
  file directly in the inbox -> 404, both before any job exists; messages never
  echo the name or a path. Job summaries replace local paths by file names.
- /query flow with the small-talk gate (Phase 13):

```
POST /query {question}
  -> classify_smalltalk(question)          (src/rag_pipeline/smalltalk.py; pure, <= 60 chars)
       category -> 200 status "smalltalk", fixed English reply, citations [],
                   sources [], llm_called false, only total_seconds measured
                   (no retrieval, no LLM, also with 0 done documents)
  -> strip_leading_greeting(question)      "hello, what is svm" -> "what is svm"
                                           (greeting + , ! . - + non-empty rest only)
  -> answer_question (retrieve -> Ollama -> check_answer), unchanged
```

  Status values: QueryStatus = AnswerStatus values + "smalltalk" (the
  evaluator and check_answer never see "smalltalk"). Categories: about >
  how_are_you > thanks > bye > greeting > ack (priority), English and Roman
  Urdu phrases, filler words ignored, both sides normalized (casefold,
  punctuation / emoji removed, letter runs collapsed). Logs: only the
  category or "leading greeting stripped". Rule-based on purpose, not an LLM
  router: an LLM deciding "chat or question" could skip retrieval or answer
  from outside knowledge (grounding), and every greeting would cost a GPU
  call that anyone could trigger over the planned public tunnel.
- /query fails closed: answer text only for answered, the fixed not-found
  message for not_found, the fixed reply for smalltalk, null for
  no_citations / bad_citations / empty;
  "not found" is HTTP 200. Errors: retrieval 503, LLM unavailable or model
  missing 503, invalid LLM response 502, LLM timeout 504; anything else 500
  (fixed body). No retry of Ollama calls (n8n retries ingestion calls; /query
  fails fast). The question is never logged or echoed.
- Admin access (api/admin.py, require_admin dependency): one shared password,
  only its scrypt hash in RAG_ADMIN_PASSWORD_HASH
  (scrypt$16384$8$1$<salt_b64>$<hash_b64>, made by scripts/make_admin_hash.py,
  validated at startup). Per request, header X-Admin-Password:

```
no hash configured            -> 503 "Admin access is not configured"
locked out (checked BEFORE scrypt; a correct password does not unlock)
                              -> 429 "Too many failed attempts; try again later"
header missing (not counted)  -> 401 "Invalid admin password"
scrypt + hmac.compare_digest
  wrong (counted; 5 in 15 min -> 15 min lockout)   -> 401 (same body)
  right (clears earlier failures)                  -> request runs
```

  The limiter is in memory and process-wide; it resets on restart. The
  password is never logged or returned.
- /upload flow (api/upload.py; the route declares no body parameter, so
  require_admin runs before the multipart body is read):

```
request.form() -> field "file" -> file name through check_filename_format (422)
  -> <inbox>/<uuid4>.part   first 5 bytes %PDF- (else 422 "File is not a PDF"),
                            bytes counted (over RAG_MAX_PDF_BYTES -> 413)
  -> name already in the inbox -> 409 (never overwritten)
  -> no-overwrite rename .part -> <name>.pdf (same folder; .part removed on any failure)
  -> single-file ingest job (202 job_id), or another job active ->
     202 job_id null "Saved; it will be ingested by the next scan"
```

  python-multipart reduces old-IE full paths ("C:\...", "\\server\...") to the
  base name before the app sees them. Duplicate content is handled by normal
  ingestion (skipped "already ingested", copy kept in processed/).
- PDF limits at ingestion (extract_pdf): RAG_MAX_PDF_BYTES (50 MiB) by stat()
  before reading, RAG_MAX_PDF_PAGES (500) by page_count before any page text;
  fixed path-free messages (PdfTooLargeError / PdfTooManyPagesError); normal
  retry and placement. documents.error_message is stored path-free.
- Hugging Face stays offline: HF_HUB_DISABLE_TELEMETRY=1 (and HF_HUB_OFFLINE=1
  with local_files_only) are set in the process before the model library is
  imported.

## n8n workflow (Phase 9)
- Workflow "RAG ingest (scheduled)", kept in git as
  n8n/workflows/rag_ingest_scheduled.json (UI edits -> re-export + run
  tests/test_n8n_workflow.py). n8n calls the API at http://127.0.0.1:8000,
  never localhost (Node resolves localhost to ::1 first, n8n disables the
  IPv4 fallback, Uvicorn binds IPv4 only -> connection refused).
- Node chain:

```
Schedule every 5 min --+
Manual run ------------+--> Start scan (POST /ingest/scan)
  -> Already running? --true--> Skip: scan already running
       | false
       v
     Wait 3s <-------------------------------+
       -> Check status (GET /status/{{ $('Start scan').first().json.job_id }})
       -> Still running? (queued/running AND $runIndex < 40) --true--+
            | false
            v
          Job succeeded? --true--> Done
            | false
            v
          Scan not succeeded (Stop and Error)
```

- Error handling: both HTTP nodes have timeout 10000 ms and Retry On Fail
  (3 tries, 5000 ms apart) for transient errors; an API that stays down fails
  the execution ("The service refused the connection"). A job that ends not
  succeeded, or is still running after 40 polls, ends in Stop and Error with
  "Scan job ... ended with status '...'". A succeeded job with failed documents
  is not an alarm. Only one published workflow calls the API.
- Staging launcher: scripts/run_api_staging.py prepare copies the live inbox
  PDFs into data/staging/<YYYYMMDD-HHMMSS>/inbox; serve starts the same app
  with RAG_* overrides pointing every store and folder into that run (safety
  check refuses live paths, exit 2). Workflows are built and tested on staging
  first. serve binds 127.0.0.1:8000 by default; `serve --port 8001` (plain
  integer 1024-65535, else exit 2) runs staging next to a live API on 8000.
- Go-live (2026-11-28): live API on data/inbox, data/chroma, data/status.db;
  workflow published; n8n started from %USERPROFILE% (its bin loads a .env from
  the cwd). The imported settings.timezone was not applied; Asia/Karachi is set
  in the UI.

## Structured output (Phase 10, PARTIAL)
- Page glossary, on demand and read-only (nothing stored, no ingestion change):

```
extract_page_glossary(doc_id, page)
  -> status store: document exists and is done (else DocumentNotFoundError /
     DocumentNotReadyError, no LLM call)
  -> get_page_chunks (Chroma get, $and doc_id + page_number, sorted by
     chunk_index; no chunks -> PageNotFoundError)
  -> messages: fixed GLOSSARY_SYSTEM_PROMPT + <source id="S#"> blocks (/query
     format, tag neutralisation) + task + grammar schema text
  -> call_structured: chat with format = grammar schema, num_predict 768
     -> truncated / thinking leaked / empty / Pydantic shape check
        (fail -> INVALID_OUTPUT, no items)
  -> check_items per item (first failure wins, every drop counted):
     too many (> 10), blank field, field too long (80/300/300), source invalid
     or out of range, evidence in no single chunk of the page (source remap
     when it is in another chunk), term not in evidence, duplicate term
  -> GlossaryResult: EXTRACTED / NONE_FOUND / ALL_REJECTED / INVALID_OUTPUT,
     item locations (page, chunk_id, filename) from the chunk, never the model
```

- structured_output.grammar_schema strips constraint keywords (lengths,
  patterns, counts, ranges, format) from the Pydantic schema: in the grammar
  they truncated text silently. Pydantic checks only the shape; every limit is
  checked per item so one bad item never invalidates the page.
- Not exposed by the API: the glossary failed its pre-registered test
  (2026-11-28). scripts/glossary_smoke.py runs it on the eval store only.

## Web UI (Phase 13)

Plain HTML/CSS/JS in `web/` (no framework, no npm, no CDN, system fonts).
One folder, two ways to serve it:

```
LOCAL (Steps A + B1, implemented)
  browser -> http://127.0.0.1:8000/  -307-> /ui/
          -> /ui/* StaticFiles(RAG_WEB_DIR, html=True), behind TrustedHost + body limit
          -> fetch("/query")  same origin (apiBase "")

PUBLIC (planned: Step C tunnel, Step D Vercel)
  browser -> https://<project>.vercel.app/   (static files only, no Functions)
          -> fetch("https://<random>.trycloudflare.com/query")
          -> Cloudflare quick tunnel -> cloudflared on this PC -> 127.0.0.1:8000
  Only POST /query (+ GET /health if needed) public over the tunnel; admin routes
  (/upload, /documents, /status, /ingest*) refused for tunnel requests,
  working from localhost. The PC must be on; the tunnel host changes on
  every restart.
```

- Mount: `/ui` after every API route; a missing or non-folder `RAG_WEB_DIR`
  (default `web`, resolved under the project root) stops `create_app`
  (`WebUiDirError`). No middleware, route or docs-off change. Before the
  mount, `create_app` registers `text/javascript` for `.js` / `.mjs` and
  `text/css` for `.css` (`mimetypes.add_type`), so content types do not
  depend on the Windows registry (Step B1).
- Files: `index.html` (two columns: query panel left, "Admin (local only)"
  placeholder right; stacks below 880 px; CSP meta tag; inline mic SVG),
  `styles.css`, `app.js` (ES module, DOM only), `js/api.js` (pure helpers,
  no DOM), `config.js` (`export const DEFAULT_API_BASE = null;` only). Every
  asset path is relative (never starts with "/").
- Design (Step B1): monochrome editorial. Palette as CSS variables only:
  ink #111111, charcoal #2b2b2b, graphite #4a4a48, stone #8a8a86, mist
  #d9d9d6, paper #f4f3f0, white #ffffff (pytest checks that no other colour
  appears). Text uses ink / charcoal / graphite (WCAG AA on paper and
  white); stone (3.2:1) is for non-text details only. System serif headings,
  system sans body, small uppercase labels, 2px corners, 1px mist borders,
  no shadow, 2px ink focus ring, errors as ink + "!" icon + ERROR label,
  answer card with an ink left rule, numbered Sources list,
  prefers-reduced-motion respected.
- Backend choice (`resolveApiBase`): page host 127.0.0.1/localhost -> ""
  (same origin); else `?api=` if it is exactly
  `^https://[a-z0-9-]+\.trycloudflare\.com$`; else `DEFAULT_API_BASE` if it
  matches; else null ("Backend not configured", Ask disabled).
- Query flow: textarea (1..1000 characters after trimming, client check only)
  -> Enter sends, Shift+Enter new line, Enter ignored during IME composition
  and while a request runs (`keyAction`) -> POST {apiBase}/query {question}
  (130 s AbortController timeout, credentials omit) -> answered: answer with
  superscript source markers + numbered, deduplicated "filename — page N"
  list; not_found: server message; smalltalk: the server reply in the
  normal answer style, no Sources block, no markers; no_citations / bad_citations / empty: one
  neutral message; total_seconds small and muted. Errors map HTTP status
  (and network / timeout) to fixed messages; non-JSON bodies are handled;
  raw bodies are never shown.
- Citation markers (`splitAnswerWithMarkers`): each `[S<n>]` (also `[s1]`,
  `[ S1 ]`, `[S1, S3]`) becomes a badge numbered by the position of that
  source's file + page in the Sources list; S numbers on the same file +
  page share a number; unknown S numbers are dropped; adjacent equal markers
  collapse.
- Voice input (Web Speech API, Step B1): mic button inside the input frame,
  shown only if `SpeechRecognition` / `webkitSpeechRecognition` exists;
  en-US, interim results, not continuous; the transcript is appended to the
  box (never auto-submitted); aria-pressed "Stop listening" while active;
  fixed error messages (`speechErrorMessage`, "aborted" silent). Audio is
  processed by the browser vendor's speech service, not locally (the UI
  says so); a local Whisper model is a possible later phase.
- Rendering rule: textContent / createElement only. innerHTML, outerHTML,
  insertAdjacentHTML, document.write, eval, new Function and string
  setTimeout are banned in `web/`, and so are localStorage, sessionStorage
  and document.cookie (nothing is stored in the browser) (pytest scan).
- Tests: `tests/test_api_web.py` (pytest) and `node --test
  "web/tests/*.test.mjs"` (built-in Node runner, no packages).
- Admin panel (Step B2, implemented; `web/js/admin.js` pure helpers + DOM
  code in `app.js`), shown only when the page is served from 127.0.0.1 /
  localhost (apiBase ""), otherwise a fixed note. Security is enforced in
  the backend; the UI only shows or hides controls:

```
Unlock: password input -> GET /documents + X-Admin-Password
          200 -> keep the password in ONE module variable (never storage,
                 cookies, URL, console, DOM attribute or message), show panel
          401 "Wrong password" | 429 "Too many attempts..." | 503 "not configured"
        the input is cleared after every attempt; Lock clears the variable
Upload: one .pdf -> POST /upload (FormData "file") + header
          202 job_id -> GET /status/{job_id} every 1.5 s (give up after 10 min)
                     -> outcome from summary.files, chunk count from GET /documents
          202 job_id null -> server note; 409 / 413 / 422 / 429 / 503 -> fixed text
Any 401 after unlocking -> panel locks ("Admin session ended. Unlock again.")
```

  Documents are a stacked list (name + status badge; "N chunks · N attempts
  · date time"; error line only when present), not a table: the right
  column is too narrow for six columns. `.layout > *` and everything inside
  the admin card have `min-width: 0` (flex/grid items otherwise refuse to
  shrink below their content and overflow the card); admin rows wrap.
- Step C1 (implemented): exposure gate, CORS setting, /query load limits
  (see API above).
- Step C2 (verified 2026-11-30 with a real quick tunnel against staging on
  8001, cloudflared 2026.11.2): cloudflared forwards Host = the random
  `<words>.trycloudflare.com` tunnel host and adds Cdn-Loop,
  Cf-Connecting-Ip, Cf-Ew-Via, Cf-Ipcountry, Cf-Ray, Cf-Visitor,
  Cf-Warp-Tag-Id, Cf-Worker, X-Forwarded-For and X-Forwarded-Proto (names
  only; no Forwarded, no X-Forwarded-Host). So a tunnel request is remote
  both by its Host and by 6 of the gate's 8 proxy headers. Through the real
  tunnel: /health status only, /query small talk + answered (q05),
  non-public routes 404, remote wrong admin passwords never lock the local
  admin, the per-minute window (3 in the test) gives 429 + Retry-After, the
  preflight from the configured origin gets ACAO and another origin does
  not. uvicorn's console access log shows the forwarded visitor address
  (app.log does not). Not verified: Cloudflare's timeout vs the 120 s LLM
  timeout (524), the real Vercel origin.
- Step D1 (implemented, no deploy): `web/vercel.json` (static, `framework:
  null`, security headers for `/(.*)`: CSP = the meta policy + `frame-ancestors
  'none'`, nosniff, no-referrer, Permissions-Policy microphone=(self) only),
  `web/.vercelignore` (tests/). Vercel project: Root Directory `web`, preset
  "Other", no build. Public mode (docs/PUBLIC_MODE.md):

```
.env: RAG_API_ALLOWED_HOSTS + "*.trycloudflare.com", RAG_API_CORS_ORIGINS = the Vercel origin
terminal 1: uvicorn ... --port 8000 --no-proxy-headers   (access log: 127.0.0.1 only)
terminal 2: scripts/run_tunnel.py --vercel-url https://<project>.vercel.app
              -> pre-check /health (+ tunnel Host) -> cloudflared quick tunnel
              -> "Share this link: https://<project>.vercel.app/?api=https://<words>.trycloudflare.com"
visitor:    Vercel page (static) --fetch--> tunnel --> 127.0.0.1:8000 /query (gate: remote)
n8n:        127.0.0.1:8000 without proxy headers (gate: local), unchanged
```

  Steps D2 (Vercel import, by the user) and D3 (end-to-end with the real
  origin) are still to do.

## Local services
n8n 127.0.0.1:5678 (npm, listens on ::) | FastAPI 127.0.0.1:8000 (web UI at /ui/) | Ollama 127.0.0.1:11434
(runs on the GTX 1080 Ti via CUDA)
