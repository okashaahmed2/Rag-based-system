# Project State

## Current position
- Phase 1: COMPLETE
- Phase 2 (PDF ingestion: PyMuPDF extraction, SHA-256 doc_id, needs_ocr, duplicate detection): COMPLETE
- Phase 3 Step 1 (page-level text cleaning): COMPLETE
- Phase 3 Step 2 (repeated header/footer removal): COMPLETE
- Phase 3 Step 3 (page-aware chunking): COMPLETE
- Phase 3 Step 4 (chunk metadata + prepare_document): COMPLETE
- Phase 3 (cleaning, header/footer removal, chunking, metadata): COMPLETE
- Phase 4 Step 1 (Sentence Transformers install, real token measurement, chunk_size 600): COMPLETE
- Phase 4 Step 2 (embeddings module): COMPLETE
- Phase 4 (embeddings): COMPLETE (commit f77f604)
- Phase 5 Step 1a (ChromaDB install + spike): COMPLETE (commit 07f9e3b)
- Phase 5 Step 1b (vector_store.py + tests + real smoke check): COMPLETE (commit 2116068)
- Phase 5 Step 1c (SQLite document status store + tests): COMPLETE (commit 18102d7)
- Phase 5 Step 2 (ingestion orchestration for one document + tests + smoke check):
  COMPLETE (commit df9450d)
- Phase 5 Step 3 (ingest_inbox: scan -> ingest -> move by status + tests + smoke):
  COMPLETE (commit 4dc8c15)
- Phase 5 (ChromaDB + SQLite + ingestion orchestration + inbox lifecycle): COMPLETE
  (commit 4dc8c15)
- Phase 6 Step 1 (retrieval with done-filter + evaluation primitives, no LLM, no real
  evaluation run): COMPLETE (commit 8a641b4)
- Phase 6 Step 2 prep (verified golden set, 15 questions): COMPLETE (commit e835fe9)
- Phase 6 Step 2 (isolated eval store + evaluation runner + first baseline run at
  600/120 MiniLM): COMPLETE (commit 8bcba2b; baseline result regenerated clean)
- Phase 6 Step 3a (dirty-flag fix + compare_eval): COMPLETE (commit 6d8a536); chunk-size
  comparison 400/80 and 800/120, rule outcome: keep 600/120
- Phase 6 Step 3b (multilingual embedding model comparison): SKIPPED by user decision
  (2026-11-23), see Key decisions
- Phase 6 Step 3 (3a results committed, 3b skipped, compare_eval labels): COMPLETE
- Phase 6 (retrieval with done-filter, golden set, isolated eval store, baseline and
  chunk-size comparison): COMPLETE (commit f1052c3)
- Phase 7 Step 0 (read-only audit) and Ollama install on D:: COMPLETE
- Phase 7 Step 1 (granite4.2:3b measurement): COMPLETE
- Phase 7 Step 2 (llm.py client + LLM settings, default 127.0.0.1): COMPLETE
  (commit 79db4b0)
- Phase 7 Step 3a (prompt builder + answer checker): COMPLETE (commit 6566a45)
- Phase 7 Step 3b (answer_question, model-proof answers, default
  llama3.2:3b): COMPLETE (commit ff40009)
- Phase 7 (local LLM, prompt with citations, NOT_FOUND behaviour): COMPLETE
- Phase 8 Step 0 (read-only FastAPI check): COMPLETE
- Phase 8 Step 1 (app factory, lifespan, shared httpx client, /health): COMPLETE
  (commit 59d53ad)
- Phase 8 Step 1c (HF model loading kept off the network): COMPLETE (commit e4f7ec3)
- Phase 8 Step 2 (jobs table, schema v2, single active job + partial unique index):
  COMPLETE (commit 0b5ae53)
- Phase 8 Step 3 (/ingest/scan, /status, background job runner, startup job
  recovery, no local paths in job summaries): COMPLETE (commit d5316b1)
- Phase 8 Step 4 (POST /ingest one inbox file, validated name, 409): COMPLETE
  (commit 87dde5a)
- Phase 8 Step 5 (POST /query, fail-closed answers, error mapping): COMPLETE
  (commit 0ee831e)
- Phase 8 Step 6 (manual end-to-end from the user's terminal): COMPLETE (2026-11-27)
- Phase 8 (FastAPI backend): COMPLETE
- GPU step (between Phase 8 and 9): COMPLETE (2026-11-27): G0 CPU baseline,
  NVIDIA driver 582.78, CUDA_VISIBLE_DEVICES removed, G2 pre-registered rule
  4/4 PASS
- Phase 9 Step 0 (read-only n8n runtime + live data check): COMPLETE (2026-11-27)
- Phase 9 Step 1 (staging launcher scripts/run_api_staging.py): COMPLETE
  (commit c81496d)
- Phase 9 Step 2 (manual poll workflow in n8n on staging): COMPLETE (2026-11-27)
- Phase 9 Step 3 (workflow as code n8n/workflows/rag_ingest_scheduled.json +
  tests, staging tests in n8n): COMPLETE (2026-11-28)
- Phase 9 go-live (live API, workflow published, first scheduled run): COMPLETE
  (2026-11-28)
- Phase 9 (n8n orchestration): COMPLETE
- Phase 10 Step 0 (read-only design check + Ollama structured-output probe):
  COMPLETE (2026-11-28)
- Phase 10 Steps 1-2 (structured output layer + page glossary): COMPLETE
  (commits b17bb7f, 54252e0)
- Phase 10 Step 3 (glossary measurement): dev FAIL (run 20261128-213349),
  diagnosis + fixes (commits 91c9604, f880245), test FAIL (run 20261128-215441)
- Phase 10 (structured extraction): PARTIAL (2026-11-28): glossary module kept,
  no /extract endpoint (failed the pre-registered test)
- Phase 11 Step 0 (read-only inventory): COMPLETE (2026-11-29)
- Phase 11 Step 1 (expected_facts, answer_eval, lexical citation check,
  check_expected_facts, run_answer_eval): COMPLETE (commit 04bb152)
- Phase 11 Step 2 (pre-registered rule 0a221f9, blind hand labels +
  compare_answer_labels bb5068b, rule PASS): COMPLETE
- Phase 11 Step 3 (pytest-cov d221375, model_construct refactor 9564dd8,
  re-run + docs/EVALUATION.md 0397431): COMPLETE
- Phase 11 (testing and final evaluation metrics): COMPLETE (2026-11-29)
- Phase 12 Step 0 (read-only reliability and security inventory): COMPLETE
  (2026-11-29)
- Phase 12 Step A (error-response hardening, request limits, exposure controls,
  api_host/api_port removed): COMPLETE (commit 6caee51)
- Phase 12 Step B1 (PDF size/page limits, path-free document errors): COMPLETE
  (commit a3feb45)
- Phase 12 Step B2 (jobs retention): COMPLETE (commit c73cdf2)
- Phase 12 Step C1 (admin password + GET /documents): COMPLETE (commit 9e532cc)
- Phase 12 Step C2 (POST /upload): COMPLETE (commit 529a262)
- Phase 12 Close (regression check + docs): COMPLETE (2026-11-29)
- Phase 12 (reliability and security): COMPLETE (2026-11-29)
- Phase 13 Step 0 (read-only inventory for the web UI + Vercel/tunnel
  deployment): COMPLETE (2026-11-29)
- Phase 13 Step A (static UI served by FastAPI at /ui + query panel, local
  only): COMPLETE (2026-11-29), browser check by the user pending
- Phase 13 answer language rule (one pre-registered attempt, d6dc310): FAIL
  on condition 4 (2026-11-29); SYSTEM_PROMPT unchanged
- Phase 13 Step B1 (monochrome editorial redesign, Enter to send, voice
  input, citation markers, MIME fix): COMPLETE (2026-11-29), browser check by
  the user pending. Step B split: B1 (this), B2 admin panel (planned)
- Phase 13 English post-check + one retry (attempt 2, pre-registered
  cc1d376): FAIL on conditions 2 and 4 (2026-11-29); code restored. Language
  attempts are CLOSED for llama3.2:3b
- Phase 13 small-talk handler (option A, rule-based, no LLM): COMPLETE
  (2026-11-29); live API restart needed to load it
- Staging launcher serve --port (commit 280fd5c): COMPLETE (2026-11-30)
- Phase 13 Step B2 (admin panel, localhost only): COMPLETE (2026-11-30);
  user browser check on staging passed functionally, two layout bugs found
  and fixed; layout re-check DONE by the user (screenshot 2026-11-30: full
  file names, meta line, nothing outside the card)
- Phase 13 Step B (B1 + B2): COMPLETE (2026-11-30)
- Phase 13 Step C1 (backend ready for a public tunnel: exposure gate, CORS
  setting, /query load limits; no real tunnel yet): COMPLETE (2026-11-30)
- Phase 13 Step C2 (real Cloudflare quick tunnel against staging, verify
  C1): COMPLETE (2026-11-30); every check passed, no code change; phone test
  by the user pending (optional)
- Phase 13 Step D1 (Vercel-ready static UI, scripts/run_tunnel.py, public
  mode docs; no deploy): COMPLETE (2026-11-30). Still to do by the user: D2
  (Vercel signup / import the repo with Root Directory = web, preset
  "Other", no build command; put the real origin in RAG_API_CORS_ORIGINS),
  then D3
- Next: see Next precise task

## Verified (with evidence)
- Phase 1: Python 3.11 venv, Git/GitHub, pyproject editable install, pydantic-settings config, logging
- extract_pdf(): page-by-page raw text, 1-based page numbers, doc_id = SHA-256 of bytes
- needs_ocr = True only when NO page has text; blank pages listed in pages_without_text
- Verified on real files: typed notes (36/36 pages text), generated scanned PDF (needs_ocr True),
  partly blank PDF ([2]), password-protected and fake PDF raise PdfExtractionError
- compute_file_doc_id(): streaming SHA-256, equal to in-memory hash
- scan_inbox(): NEW / DUPLICATE_IN_SCAN / ALREADY_KNOWN / ERROR; renamed copy detected as duplicate
- clean_page_text(): pure, idempotent; NFC (not NFKC); line endings; ligatures;
  Zs spaces -> " "; removes U+00AD, U+200B, U+FEFF, C0/C1 controls, DEL;
  U+2028/U+0085 -> \n, U+2029 -> \n\n; whitespace collapse; lowercase-lowercase
  hyphen join; 3+ newlines -> 2
- clean_pages(): same count, order and page_numbers; empty pages kept
- Real file (36-page notes): pages 36/36, numbers unchanged, chars
  19,581 -> 16,814, idempotent on all pages; Roman Urdu, math symbols, emoji intact
- remove_repeated_headers_footers(): EXACT keys (constant headers) and PAGE_NUMBER keys
  (page-number-like lines only, via PAGE_NUMBER_KEY_PATTERN); edge region = first/last
  2 non-empty lines; threshold >= 3 text pages and >= 50% of text pages; removal by
  line index only in the matching region; empty pages kept; page_numbers preserved
- Synthetic 8-page PDF: header + "Page N of 8" removed, all body kept, header/footer
  extracted as first/last lines. All inbox PDFs: nothing wrongly removed
- chunk_pages(): chunks never cross pages, len <= chunk_size, exact slices
  (text == page_text[char_start:char_end]), full coverage of non-whitespace text,
  sequential chunk_index; overlap starts at the earliest sentence start (else word
  start) inside the last chunk_overlap characters of the previous chunk
- Settings RAG_CHUNK_SIZE=600 (was 800 until Phase 4 Step 1), RAG_CHUNK_OVERLAP=120
  (characters) with validation (size >= 100, 0 <= overlap < size)
- Real data, two-column research paper: 4 pages, 19 chunks, 15/15 same-page pairs
  overlap 82-120 chars, column-by-column reading order, 32 hyphen joins
  (3 spot-checked correct), header "preprint. under review." and page numbers removed
- Real data, lecture slides: 15 slides -> 15 chunks, course header removed from
  14 slides, slide titles kept
- Hyphen joins on real data (research paper, see above)
- Header/footer removal on real PDFs (research paper header + page numbers,
  lecture course header)
- prepare_document(): extract -> clean -> header/footer removal -> chunk ->
  DocumentChunk(chunk_id=f"{doc_id}:{chunk_index}", doc_id, filename basename,
  page_number, chunk_index, text, char_start, char_end); to_metadata() flat str/int,
  no text; needs_ocr returns 0 chunks without an exception; PdfExtractionError propagates
- Real files: research paper 19 chunks, slides 15 chunks, scanned needs_ocr True with
  0 chunks, invalid and password PDFs raise PdfExtractionError, renamed copy has the
  same doc_id and chunk_ids
- Lecture07 slides 8/13 human check: both fine (text complete, readable order)
- all-MiniLM-L6-v2 loads on CPU (torch +cpu), 384-dim, max_seq_length 256;
  model README says trained at 128 tokens; warm load ~0.4 s, encode ~0.03 s
- Silent truncation proven: chunk over 256 tokens -> cos(full, first 254 tokens) =
  1.000000, max diff 0.0; cos(full, tail) = 0.40
- Token report at 800/120: 110 chunks, max 298, 2 over 256, 51 over 128
- Token report at 600/120: 129 chunks, median 116, p95 177, max 241, 0 over 256,
  48 over 128
- embeddings.py: load_embedding_model (lazy import, CPU, lru_cache per
  (name, local_files_only), errors -> EmbeddingError), count_tokens, embed_chunks
  (normalized float32 (n, 384), order kept, over-limit WARNING + over_limit_chunk_ids,
  empty input skips encode), embed_query (same model + normalization)
- Importing rag_pipeline.embeddings loads neither sentence_transformers nor torch
  (subprocess test)
- Real smoke check: 129 chunks -> (129, 384), norms 1.000000, 0 over limit,
  embed 5.11 s; sanity query "What is a decision tree?" -> top-1 Lecture07 page 4
  (0.838), next 0.580
- local_files_only=True loads from cache with network blocked; flag off with network
  blocked stalled 110 s before cache fallback; uncached model with flag on ->
  EmbeddingError
- Local .env with one line RAG_EMBEDDING_LOCAL_FILES_ONLY=true, git-ignored;
  Settings read True and keep chunk_size 600 from the code default
- chromadb 1.5.9 installed (50 new packages, no upgrades/downgrades, pip check clean,
  +221.0 MB site-packages); pinned >=1.5,<2; editable reinstall changed nothing
- Chroma spike (scripts/chroma_spike.py, temp dir, fake normalized 384-dim vectors):
  PersistentClient with anonymized_telemetry=False; cosine set via
  configuration={"hnsw": {"space": "cosine"}} and read back as "cosine";
  collection metadata embedding_model/embedding_dim read back after reopen;
  embedding_function=None -> query_texts raises ValueError, ~/.cache/chroma not
  created; add() with ids/embeddings/documents/flat metadata round-trips;
  query_embeddings distance == 1 - dot (max diff 6e-08); upsert-only leaves 2
  orphans, delete(where doc_id) + add leaves exactly 3, other doc untouched;
  count/metadata/cosine persist after reopen (same process after
  clear_system_cache, and fresh process); get_max_batch_size() = 5461
- RSS: 34.3 MB before import, 71.0 MB after import chromadb (0.93 s), 91.5 MB after
  the spike
- Store folder cannot be deleted by the process that opened it (PermissionError,
  WinError 32 on HNSW data_level0.bin, and on chroma.sqlite3 in a second run, even
  after clear_system_cache); deletable
  after process exit
- Chroma add() with an existing id is silently ignored (no exception, no warning,
  old record kept) — spike check l
- Chroma 1.5.9 probes: missing collection -> NotFoundError; top_k > count returns all
  without warning; empty collection query -> no results; wrong dimension ->
  InvalidArgumentError; collection names need 3-512 chars [a-zA-Z0-9._-]
- vector_store.py (tests, real Chroma in tmp_path, fake vectors): new collection saves
  model/dim metadata + cosine; reopen with same settings keeps data (also in a fresh
  subprocess); different model or dim -> VectorStoreError and saved metadata
  unchanged; missing metadata or l2 space -> VectorStoreError; replace 5 then 3 ->
  exactly ids :0..:2 with new texts, other doc untouched; 0 chunks -> doc emptied;
  replace twice -> identical content; 9 invalid inputs -> VectorStoreError with no
  delete/upsert call and store unchanged; max_batch_size=2 -> upserts of [2, 2, 1];
  batch capped by client limit; metadata round-trip == to_metadata(); query sorted
  by distance, similarity == 1 - distance == dot (1e-5), int page/chunk_index,
  top_k > count returns all, empty -> [], wrong shape / bad top_k / inf ->
  VectorStoreError; no chunk text in logs
- Settings RAG_CHROMA_PATH (default data/chroma, resolved under project root) and
  RAG_CHROMA_COLLECTION_NAME (default chunks, stripped, non-empty); data/chroma
  covered by the existing .gitignore rule data/chroma/
- Real smoke check (scripts/vector_store_smoke.py, temp store, real model with
  local_files_only from .env): 129 chunks submitted incl. the renamed copy, 86
  stored (copy adds none: same doc_id and ids); research paper 24, Lecture07 17,
  partly blank 2, scanned needs_ocr 0, SVM 43 (+ copy 43); invalid and password PDFs
  skipped with PdfExtractionError; "What is a decision tree?" -> top-1 Lecture07
  page 4, similarity 0.838088 (Phase 4: 0.838), then pages 5/3/2/14 at 0.580-0.560;
  re-run replace of SVM: 43 -> 43, total 86 -> 86
- status_db.py (63 tests, real SQLite file in tmp_path, fake clock): initialize
  creates folder/table/index, user_version 1, twice harmless, version 2 -> error;
  constructor touches nothing; use before initialize -> StatusStoreError and no
  file created (read-write URI open); pending -> processing -> done (chunk_count,
  updated_at increases, created_at kept), needs_ocr (0), failed (message stripped),
  retry clears error and attempts 2; all 12 invalid state/action pairs and 4 unknown
  doc_id actions raise and leave the row unchanged; register of an existing doc
  returns it unchanged; known_doc_ids matrix for max_attempts 1/2/3; recover_interrupted
  changes only processing rows (count 3, attempts kept, idempotent), then retryable
  or known by attempts; new StatusStore on the same file sees the data; CHECK
  constraints reject bad status / negative attempts / negative chunk_count via raw
  SQL; quotes, SQL-injection-like text, Roman Urdu, emoji and Urdu script round-trip;
  message > 2000 chars trimmed, empty rejected; naive clock rejected; non-UTC clock
  stored as UTC ("2026-11-20T12:00:00.000000+00:00"); db file deletable in the same
  process after use incl. a failed transition (connections closed on Windows);
  scan_inbox(known_doc_ids=store.known_doc_ids(3)) -> done and 3-attempt failed
  ALREADY_KNOWN, 2-attempt failed and unregistered NEW
- Settings RAG_STATUS_DB_PATH (default data/status.db, resolved under project root;
  ignored by the existing .gitignore rule *.db) and RAG_MAX_INGEST_ATTEMPTS
  (default 3, >= 1)
- SQLite library 3.45.1 (Python 3.11.9 stdlib sqlite3)
- prepare_document can return 0 chunks with needs_ocr False: a PDF whose pages hold
  only "Page N of 3" footers or one repeated header (3 pages) has text but all of it
  is removed by header/footer removal -> ingestion marks it failed "no chunks
  produced" (test_text_without_chunks_fails)
- ingestion.py (31 tests, tmp_path SQLite + Chroma, stub model, real PyMuPDF PDFs):
  happy path DONE with chunk_count == Chroma count == SQLite chunk_count, attempts 1;
  needs_ocr -> NEEDS_OCR, 0 chunks, 3 stale chunks cleared; invalid and password
  PDFs -> FAILED "PdfExtractionError", attempts 1, no chunks; done / needs_ocr docs
  and a renamed copy -> SKIPPED "already ingested" with prepare/embed/replace never
  called; processing -> SKIPPED "in progress"; retry after failure -> DONE attempts 2,
  error cleared; 3 failures -> SKIPPED "attempts exhausted", no work; injected
  Chroma upsert failure after delete (simulated fault: patched Collection.upsert
  raising InternalError) -> FAILED (VectorStoreError), doc has 0 chunks,
  normal retry -> DONE with exact ids :0..:n-1 (no orphans from n+4 stale chunks),
  other doc untouched; KeyboardInterrupt in replace propagates, status stays
  processing, recover_interrupted -> failed, next ingest DONE attempts 2; embedding
  failure -> FAILED and existing chunks unchanged; doc_id mismatch -> FAILED "file
  changed during processing"; missing file -> FAILED, doc_id None, nothing
  registered; StatusStoreError from register/mark_processing/mark_done/mark_failed
  re-raised with a CRITICAL log; no chunk text in logs; no file moved or changed;
  build_ingest_context runs recovery, uses the model's dimension (12) and the
  settings model name, rejects a collection saved with another model, reports model
  and status store failures as IngestionSetupError
- Real smoke check (scripts/ingestion_smoke.py, temp Chroma + SQLite, real model,
  local_files_only from .env, 600/120): run 1 research paper 24, Lecture07 17,
  partly blank 2, SVM 43 DONE; scanned NEEDS_OCR 0; svm_copy_renamed SKIPPED
  "already ingested"; invalid and password FAILED (PdfExtractionError), attempts 1;
  Chroma 86, SQLite 7 rows. Run 2: all SKIPPED except the 2 FAILED again with
  attempts 2; Chroma 86, SQLite 7. Query "What is a decision tree?" -> top-1
  Lecture07 page 4, similarity 0.838088. Inbox files unchanged (names, sizes, mtimes);
  data/chroma and data/status.db never created
- Expected ingest failures (invalid / password PDF, no chunks) log one ERROR line
  without traceback; an unexpected RuntimeError logs the traceback (tests)
- inbox_ingestion.py (28 tests, tmp folders, tmp SQLite + Chroma, stub model):
  destination_for matrix (done -> processed, needs_ocr -> needs_ocr, failed at/over
  max -> failed, failed below max / pending / processing / unregistered -> None);
  safe_move: free name, collisions -> " (1)" / " (2)" with existing files
  byte-identical, FileExistsError race -> next name, Windows os.rename refuses to
  overwrite (FileExistsError), PermissionError propagates with the source kept;
  mixed inbox run 1 -> text + renamed copy in processed, scanned in needs_ocr,
  invalid + password stay (attempts 1), Chroma holds the text doc's chunks once;
  runs 2 and 3 -> invalid + password move to failed after attempt 3, run 4 ingests
  nothing (spy); duplicate in the same scan ingested once, both in processed; later
  copy of a done doc moved without ingestion; injected PermissionError on the move
  -> file stays, status done, reported, next run moves it without re-ingestion;
  processing record's file stays; scan ERROR file stays and is reported; collision
  with an existing different file in processed -> "a (1).pdf", old file untouched;
  file-content multiset across the four folders identical before/after every run;
  empty inbox -> empty report; files moved into a subfolder of the inbox are not
  rescanned; a destination equal to the inbox is rejected
- Settings RAG_NEEDS_OCR_DIR (default data/needs_ocr, resolved under project root);
  .gitignore rule data/needs_ocr/* added (it was not ignored)
- Real smoke check (scripts/inbox_smoke.py, COPY of data/inbox in a temp dir, temp
  folders/Chroma/SQLite, real model): run 1 processed = research paper, Lecture07,
  partly blank, SVM, svm_copy_renamed; needs_ocr = scanned; inbox = invalid +
  password (attempts 1); Chroma 86. Run 2: same folders, attempts 2. Run 3: invalid
  + password in failed (attempts 3), inbox empty, Chroma 86, SQLite 7. Query top-1
  Lecture07 page 4, 0.838088. data/inbox names, sizes and mtimes identical before
  and after
- Chroma 1.5.9 probe (temp dir, 9 fake 4-dim vectors, docs A/B/C x 3):
  query(query_embeddings, where={"doc_id": {"$in": [...]}}) works; one-element list
  works; n_results > matches returns all matches without error ($in [B], n=50 -> 3);
  no match -> []; EMPTY list -> builtins.ValueError "Expected where operand value to
  be a non-empty list ..." (not a ChromaError); filtered order equals the unfiltered
  order minus the excluded documents
- retrieve(): only chunks of done documents (failed doc with the query's own vector
  excluded at top_k 1/3/50; pending, processing, failed, needs_ocr and unregistered
  doc_ids excluded); no done docs -> [] without embedding or querying; top_k >
  matches -> all matches; order by distance across documents; invalid query/top_k
  -> RetrievalError; recover_interrupted never called (spy; processing row stays
  processing); no chunk or query text in logs (tests only, tmp stores, stub model)
- build_retrieval_context(): missing status db or Chroma folder -> RetrievalError
  and nothing created; folder present but collection missing -> RetrievalError
  "Collection 'chunks' not found ...; run ingestion first" and a fresh client still
  lists no such collection; model/collection mismatch -> RetrievalError
- open_collection(create=False): missing folder or collection ->
  CollectionNotFoundError, nothing created; existing collection opens; saved model,
  dimension and space still checked; create=True (default) unchanged
- query_by_embedding(doc_ids=...): pre-filter in Chroma; empty / invalid doc_ids ->
  VectorStoreError
- evaluation.py: loader validation with line numbers (28 parametrized error cases), Roman Urdu +
  emoji round-trip, UTF-8 BOM accepted; worked example ranks [1, 3, None] ->
  hit@1 1/3, hit@5 2/3, MRR@5 (1 + 1/3)/3; rank > k is a miss
- scripts/list_doc_ids.py: renamed copy -> same doc_id; folder unchanged (tests only)
- Golden set eval/golden_set.jsonl verified 2026-11-23 (PyMuPDF draft + pdftotext
  cross-check of every doc_id, page and negative): 15 questions, 13 answerable,
  2 negative; 4 LACE paper, 4 Lecture07, 5 SVM/KNN/K-Means Roman Urdu notes; tags
  comparison 4, definition 2, fact 5, table 2, roman_urdu 5, negative 2;
  load_golden_set passes. SVM,K-mean,KNN.pdf IS the 36-page Roman Urdu notes
  (264 of 2405 words are hai/ka/ki/ke/nahi/aur/mein/ko); there is no separate
  English SVM document
- evaluate(): worked example [1, 3, None] -> hit@1 1/3, hit@3/5/10 2/3, MRR@10 4/9;
  per-tag split; tag without answerable questions -> None (not 0); negatives excluded
  from metrics but in the similarity summary; relevant page only at rank 7 -> miss at
  5, hit at 10; empty retrieve result; deterministic to_dict (tests, fake retriever)
- run_eval.py logic (tests, stub model): corpus copied once (copy2, inbox unchanged);
  manifest mismatch (chunk_size, chunk_overlap, model name, corpus) refused before
  any model load or store open; unreadable manifest refused; rebuild embeds nothing;
  golden doc_id not done -> error naming each doc_id and its question ids
- BASELINE (real run 2026-11-23, scripts/run_eval.py, store
  data/eval/stores/all-minilm-l6-v2_600_120, MiniLM dim 384, 600/120, corpus = copy of
  the 8 inbox PDFs; ingest done 4, failed 2, needs_ocr 1, skipped 1; 60.3 s):
  OVERALL (13 answerable) hit@1 0.692, hit@3 0.846, hit@5 1.000, hit@10 1.000,
  MRR@10 0.795. Per tag: comparison 4 -> 1.000/1.000/1.000/1.000 MRR 1.000;
  definition 2 -> 1.000 all, MRR 1.000; fact 5 -> 0.400/0.600/1.000/1.000 MRR 0.600;
  roman_urdu 5 -> 0.600/0.800/1.000/1.000 MRR 0.750; table 2 ->
  0.500/1.000/1.000/1.000 MRR 0.667; negative 2 -> n/a
- Baseline ranks: q01 3, q02 1, q03 1, q04 1, q05 1, q06 4, q07 1, q08 1, q09 1,
  q10 4, q11 1, q12 2, q13 1 (misses at 1: q01 top-1 LACE p1, q06 Lecture07 p6,
  q10 SVM notes p3, q12 SVM notes p17)
- Baseline similarity: answerable top-1 min 0.363 (q10), median 0.651, max 0.809
  (q04); negatives top-1 q14 0.253, q15 0.218 (both below every answerable top-1)
- Second run on the same store: results identical (compared with the saved file), 9.2 s;
  the 6 done/needs_ocr/duplicate files SKIPPED; invalid + password PDFs retried
  (attempt 2) and failed at extraction (no embedding)
- data/inbox names/sizes/mtimes identical before and after both runs; data/chroma
  and data/status.db not created; results file contains 0 of 15 question texts
- run_eval dirty flag (Step 3a): untracked eval/results/ file -> clean; untracked file
  elsewhere -> dirty; modified tracked file (incl. a tracked result file) -> dirty
  (tmp git repo tests). Real: the 800/120 run started with the untracked 400_80
  result present and recorded dirty false
- compare_eval.py: deltas, better/worse/same, OUT-TOP5 flags, similarity, rule check;
  different question ids/order, answerable flags or ks refused with exit 2 (tests)
- Token reports on the eval corpus (measure_chunk_tokens.py with RAG_INBOX_DIR /
  RAG_CHUNK_SIZE / RAG_CHUNK_OVERLAP env overrides, HF_HUB_OFFLINE=1; overall counts
  include the duplicate SVM copy, as the 600/120 figures did):
  400/80: 183 chunks, median 84, p95 143, max 167, 0 over 256, 13 over 128;
  800/120: 110 chunks, median 122, p95 214, max 298, 2 over 256 (LACE chunks 9 and 13,
  280 and 298 tokens, truncated at embedding), 51 over 128 (= Phase 4 figures);
  600/120 (Phase 4): 129 chunks, median 116, p95 177, max 241, 0 over 256, 48 over 128
- Step 3a runs (commit 6d8a536, dirty false, own stores all-minilm-l6-v2_400_80 and
  _800_120, each ingest done 4 / failed 2 / needs_ocr 1 / skipped 1):
  400/80: hit@1 0.615, hit@3 0.846, hit@5 1.000, hit@10 1.000, MRR@10 0.753 (-0.042);
  800/120: hit@1 0.615, hit@3 0.769, hit@5 1.000, hit@10 1.000, MRR@10 0.746 (-0.049)
  vs baseline 600/120 0.692 / 0.846 / 1.000 / 1.000 / 0.795
- Rank changes vs 600/120: 400/80 worse q01 3->4, q03 1->3, q06 4->5, better q10 4->2;
  800/120 worse q01 3->4, q03 1->2, q10 4->5; all other questions same; no answerable
  question outside the top 5 in any config
- Per tag (MRR@10, 600 / 400 / 800): fact 0.600 / 0.507 / 0.490; roman_urdu 0.750 /
  0.800 / 0.740; table 0.667 / 0.625 / 0.625; comparison and definition 1.000 in all
- Negatives top-1: 400/80 q14 0.289, q15 0.231 (higher than 600/120's 0.253 / 0.218);
  800/120 equal to 600/120. Lowest answerable top-1: 0.415 at 400/80, 0.363 otherwise
- DECISION RULE OUTCOME (mechanical, compare_eval): 400/80 FAIL (MRR -0.042),
  800/120 FAIL (MRR -0.049); hit@5 and the top-5 condition held for both ->
  600/120 stays; Settings defaults unchanged
- compare_eval.py labels: runs sharing a model show the chunk part ("600_120",
  "400_80", "800_120") plus a "(all runs use model ...)" note; different models show
  full, untruncated config names (tests); the real 3-file comparison re-run gives the
  same numbers and the result files' SHA-256 hashes are unchanged
- 724 pytest tests passing
- Ollama 0.40.17 on D:\Ollama\app, models in D:\Ollama\models (user
  OLLAMA_MODELS), nothing on C:; llama3.2:3b and granite4.2:3b pulled
- granite4.2:3b: loaded 2.7 GB, 100% CPU, context 4096 default; prompt eval
  ~118 tok/s, generation 15-17 tok/s; RAG prompts with think:false leak
  reasoning ending in "</think>" (template enable_thinking defaults True)
- localhost vs 127.0.0.1: wall - Ollama total = 2.20 s vs 0.15 s (3+3 runs);
  DNS order ::1 then 127.0.0.1; Ollama listens on 127.0.0.1:11434 only
- llm.py (MockTransport tests): exact request body; ns -> s; thinking field
  dropped; "</think>" strip (one/two blocks, unclosed "<think>" -> "");
  done_reason length -> truncated; error mapping; no prompt/answer text in logs
- answering.py (pure + fake retrieve/chat tests): message structure, S
  numbering, tag neutralisation, every check_answer branch incl. NOT_FOUND
  line rule; no chunks -> chat never called; [S#] -> file/page mapping
- Golden set, llama3.2:3b, top_k 5, rule 5 "1 to 3 short sentences":
  10/13 answerable ANSWERED with citation hit, negatives 2/2 NOT_FOUND,
  0 errors, 0 thinking leaks, 0 truncated, median wall 7.5-7.9 s, max prompt
  1330 tokens; identical answers on re-run (temperature 0)
- Mentor review of that run: 10/13 fully correct (granite after "</think>"
  also 10/13, with 2 timeouts); misses q01, q03 (NOT_FOUND) and q12 (wrong
  citation p.20)
- A query-only run changes the eval store's Chroma file bytes; status.db and
  manifest.json unchanged; retrieval results reproduced exactly
- 948 pytest tests passing
- fastapi 0.165.0 + starlette 1.10.0 installed (nothing else changed); uvicorn
  0.54.0 declared; port 8000 free (Phase 8 Step 0)
- Lifespan builds the ingest context once (document recovery once), then job
  recovery once; RetrievalContext derived from the ingest context (one Chroma
  client, one model); shared httpx.Client closed on shutdown (tests + real
  Ctrl+C: "API stopped: HTTP client closed")
- /health plain def; Ollama problems -> 200 "degraded"; fixed DocumentCounts +
  active_job
- HF: huggingface_hub 2.4.0 sent GET {ENDPOINT}/api/agent-harnesses on every
  model load even with local_files_only=True (build_hf_headers -> detect_agent
  -> _fetch_registry; cached 24 h in ~/.cache/huggingface/.agent_harnesses.json;
  independent of agent env vars). apply_hf_runtime_env (setdefault
  HF_HUB_DISABLE_TELEMETRY=1; HF_HUB_OFFLINE=1 with local_files_only), called in
  load_embedding_model before the sentence_transformers import -> no Hub
  request, cache file not recreated
- Schema v1 -> v2 keeps documents rows byte-identical (tests + eval-store copy,
  7 rows, original hash unchanged); single active job: 50 rounds x 2 threads,
  exactly one job per round (repeated); idx_jobs_one_active rejects a 2nd
  active row
- /ingest/scan: double POST -> same job_id, already_running true; scan after
  finish -> new job; /status latency during ingestion median ~5 ms, max 17-29 ms
- /ingest: bad names (../, C:\..., .txt, CON.pdf) -> 422 with no job row;
  missing -> 404; while a scan runs -> 409 with the scan's job_id; same name
  again after success -> 404 (file already moved to processed)
- /query: no done docs -> 200 not_found without LLM; Ollama on a closed port ->
  503 "LLM server unavailable"; 3 queries during a scan embedded concurrently
  with ingestion, no errors (light test, not a stress test)
- Step 6 end-to-end (user's terminal, temp copy of data/inbox, llama3.2:3b on
  CPU): startup 5.92 s; scan 2.05 s (done 4, failed 2, needs_ocr 1; 86 chunks);
  q06 answered "Outlook ... 0.246" citing Lecture07 p.9 (expected) + p.5, 6.0 s;
  q14 (negative) not_found 4.4 s; q03 not_found 6.9 s (same miss as Phase 7)
- G0 CPU baseline (Ollama 0.40.18, llama3.2:3b, 100% CPU, uncached run):
  10/13 answered+hit, negatives 2/2, 0 errors/truncated, median wall 7.85 s,
  max 10.94 s, prompt eval ~153 tok/s, generation ~18 tok/s, cold load 22.4 s
- G2 GPU (driver 582.78, server.log: library=CUDA compute=6.1, cuda_v12
  backend, 29/29 layers offloaded, ollama ps 100% GPU, ~2.9 GB VRAM): uncached
  run 10/13, 2/2, 0 errors/truncated, median wall 0.96 s, max 2.46 s (q01, first
  question incl. warm-up), prompt eval ~2580 tok/s, generation ~94 tok/s;
  no status or citation-hit change vs CPU (q04 43 vs 47 completion tokens)
- 1237 pytest tests passing
- Phase 9 Step 0 (read-only): n8n 2.14.2 via npm (C:\Users\xt\AppData\Roaming\npm),
  data folder %USERPROFILE%\.n8n (own database.sqlite, existed since
  2026-04-06, practice workflows only); installed defaults: port 5678 listen ::,
  task-runner broker 127.0.0.1:5679, NODES_EXCLUDE executeCommand +
  localFileTrigger, file access ~/.n8n-files; `n8n` == `n8n start`; the n8n bin
  loads dotenv from the cwd and disables autoSelectFamily; Node resolves
  localhost ::1 first (verbatim); live inbox 8 PDFs fully backed up (SHA-256)
  in data/eval/corpus
- Phase 9 Step 1: run_api_staging.py prepare/serve (33 tests); n8n probe
  http://localhost:8000/health -> "The service refused the connection",
  http://127.0.0.1:8000/health -> 200; staging startup 8.44 s, stores created
  only under the run folder
- Phase 9 Step 2 (manual poll workflow, staging): run 1 job 4.80 s: done 4
  (86 chunks), needs_ocr 1, failed 2 left in inbox, duplicate moved without
  ingestion, 2 polls; an extra scan (likely "Execute step" on the POST node)
  gave attempt 2; next run attempt 3 moved both bad PDFs to failed/; empty
  inbox -> job succeeded; new job_id after a finished job, already_running false
- Phase 9 Step 3: workflow JSON with typeVersions from the installed n8n files
  (httpRequest 4.4, wait 1.1, if 2.3, noOp 1, manualTrigger 1, scheduleTrigger
  1.3, stopAndError 1); tests/test_n8n_workflow.py (17 tests); import accepted
  (11 nodes); live export vs repo file: no logic difference (export omits
  default-valued parameters and adds n8n default settings)
- Phase 9 Step 3 staging tests in n8n: happy path Done with failed documents
  (no alarm); Skip branch on already_running (reported by the user); guard set
  to 0 -> "Scan job ... ended with status 'running'"; API stopped -> Start scan
  error "The service refused the connection"; one Start scan took 10.189 s and
  succeeded; imported settings.timezone not applied (America/New_York) -> set
  Asia/Karachi in the UI, verified in the trigger output
- Real-console Ctrl+C on the staging launcher: "API stopped: HTTP client
  closed" and "Ctrl+C received, waiting for the server to stop"
- Go-live (2026-11-28): 5 test PDFs moved by the user to data/test_pdfs/ (sizes
  unchanged); live inbox LACE, Lecture07, SVM notes + the user's new
  Phase8_Concepts_and_Interview_QA.pdf; live API created data/status.db and
  data/chroma, startup 22.61 s (~21 s before the model load line); workflow
  published; schedule tick 16:15:19 -> job succeeded 7.40 s, 3 polls, done 4:
  LACE 24, Lecture07 17, Phase8 63, SVM 43 = 147 chunks, all 4 moved to
  data/processed
- Go-live /query: Outlook question -> "0.246" citing Lecture07 p.9 (first call
  33.8 s incl. Ollama GPU cold load 32.57 s); "Why are the FastAPI endpoint
  handlers plain def instead of async def?" -> cites
  Phase8_Concepts_and_Interview_QA.pdf p.11 (similarity 0.63), 1.57 s; a
  compound RAG + SVM question cited SVM notes p.32 and LACE p.1 (retrieval split
  across topics)
- 1287 pytest tests passing
- Phase 10 Step 0 probe (Ollama 0.40.19, llama3.2:3b): a dict format incl.
  $defs/$ref is accepted; maxLength in the grammar silently truncated a term
  ("stochastic gradient descent" -> "stochastic gradient"); done_reason length
  -> broken JSON; ~70 completion tokens per item; the model invented an item on
  sources without definitions
- Chroma 1.5.9: get() with where {"$and": [doc_id $eq, page_number $eq]} works;
  get() rows are not returned in chunk_index order (get_page_chunks sorts)
- llm.py format / num_predict are keyword-only; payloads without them are
  byte-identical to before (test compares the request bytes)
- Phase 10 dev result (run 20261128-213349, 8 dev pages): FAIL on condition 2
  (4/6; LACE p.1 and Lecture07 p.6 had no correct item, Lecture07 p.6's only item
  "Gini" was wrong); conditions 1 (0/8), 3 (1/5 = 20%), 4 (1/2), 5 (warm median
  1.04 s) passed. Labels by user + mentor
- Phase 10 diagnosis (4 dev pages): EVIDENCE_NOT_IN_SOURCE items: WRONG_SOURCE
  4/6 (exact text, other chunk of the same page), NOT_IN_ANY_CHUNK 2 (characters
  changed by the model: ". . ." -> "...", formula symbols); TERM_NOT_IN_EVIDENCE
  3 (term in the cited chunk, not in the copied evidence)
- Phase 10 test result (run 20261128-215441, 8 test pages, one attempt): FAIL.
  Labels: LACE p.3 2 accepted, both wrong (LACE definition not supported by its
  evidence, a figure caption; an ablation-table row as evidence); partly_blank
  p.1, Lecture07 p.7, Lecture07 p.10: 0 accepted (p.10: 4 blank_field drops);
  SVM p.7 Kernel wrong (definition from the page, evidence does not support it;
  borderline); SVM p.10 KNN correct. Negatives: Lecture07 p.9 0 accepted; SVM
  p.26 3 accepted (K, WCSS, Group), all wrong (outside-knowledge definitions,
  evidence "K = 1", "WCSS high.", "Group 1"). Conditions: (1) 0/8 PASS, (2) 1/6
  FAIL (2/6 even if Kernel counted), (3) 3/4 = 75% wrong FAIL, (4) 1/2 PASS,
  (5) warm median 0.89 s over the 8 pages of run 1 (0.81 s over all 16 runs)
  PASS. 3/16 pages differed between the two runs at temperature 0 (dev 2/8,
  test 1/8)
- 1493 pytest tests passing
- Golden set has expected_facts on all 13 answerable questions (18 groups),
  every group found on an expected page (check_expected_facts exit 0) and
  checked by hand against the PDFs by the mentor (2026-11-29)
- fact_matches: NFC + casefold + whitespace collapse, word boundaries
  (?<!\w)ALT(?!\w): "0.24" does not match "0.246", "similar" does not match
  "similarly"
- Answer run 20261129-040010 (llama3.2:3b, GPU, top_k 5, copy of 600_120):
  correct 10, abstained 2 (q01, q03), wrong 1 (q12), negatives 2/2
  correct_refusal; error/invalid/truncated 0; lexical supported 10,
  unsupported 1 (q12, missing "initial centroid"), not_applicable 4; wall
  median 0.98 s, max 27.57 s (first question, cold load)
- PRE-REGISTERED Phase 11 rule PASS: auto vs blind hand labels 13/13
  answerable + 2/2 negatives, false-correct 0; labels committed (bb5068b)
  before the reveal
- Re-run 20261129-154721: 15/15 identical outcomes, citations and answer
  texts; median 1.12 s, max 31.02 s (q01, 28.07 s model load)
- Coverage (pytest-cov 7.1.0, coverage 7.17.5, source rag_pipeline, branch):
  lines 98.24% (2851/2902), branches 95.65% (637/666); lowest vector_store
  90.24%, extraction 93.41%, api/validation 93.55%, status_db 94.90%,
  embeddings 97.01%
- prepare_document(path, *, chunk_size, chunk_overlap): per-file chunk count
  and SHA-256 identical before/after the refactor on all 8 corpus files
- 1641 pytest tests passing
- Phase 12 Step 0 (read-only): only Ollama listening (127.0.0.1:11434); live
  status.db (mode=ro) 4 done documents, 5 scan jobs (4 empty scans), 0
  error_message values with a drive path; app.log 931 lines, 230 with ":\",
  never rotated; 1641 tests; data fingerprint identical before/after. Found: a
  422 body echoed the submitted value (question marker echoed: True), no HTTP
  body size limit (uvicorn has no body option), /docs and /openapi.json on,
  api_host/api_port read by nothing for binding
- Phase 12 Step A on staging (run 20261129-163416, real uvicorn): /health 200
  with ollama.error null and no URL/":\"/OS text; Content-Length 200000 -> 413;
  chunked body > 65536 -> 413; Host evil.example -> 400; /docs, /openapi.json,
  /redoc -> 404; 1500-char question -> 422 without the marker; /ingest/scan
  with Host 127.0.0.1:8000 -> 202, job succeeded; a real 500 (staging
  status.db held under an exclusive lock > 5 s) -> {"detail": "Internal server
  error"}, exactly one traceback entry in app.log, uvicorn also printed
  "Exception in ASGI application" on its console; Ctrl+Break stopped uvicorn
  cleanly; live data fingerprint identical; an old .env with RAG_API_HOST /
  RAG_API_PORT is ignored (extra="ignore", tested); 1717 tests
- Phase 12 Step B on staging (run 20261129-165321, RAG_MAX_PDF_PAGES=3, 8 eval
  PDFs + a synthetic 4-page PDF): synthetic failed on attempt 1 with
  "PdfTooManyPagesError: 4 pages exceeds the limit of 3"; LACE (4 pages),
  Lecture07 (15) and SVM (36) failed the same way (test limit); partly_blank
  (3 pages) done; scanned_notes needs_ocr; not_a_pdf and password failed; the
  SVM duplicate stayed in the inbox (its document failed, attempts 1); 0
  documents.error_message values with ":\". Run 20261129-165434 (default
  limits, Lecture07 only): done, 17 chunks; golden q05 answered citing
  Lecture07 p.4 and p.5. Live fingerprint identical; 1768 tests
- Phase 12 Step C on staging (run 20261129-171341, throwaway hash in the
  staging process env only): /documents without header 401, with header 200;
  /upload Lecture07 -> 202 -> job succeeded -> /documents lists it done (17
  chunks); the same upload again -> 202, job succeeded, skipped "already
  ingested", kept as "Lecture07_DecisionTrees (1).pdf" in processed/; a .txt
  renamed .pdf -> 422 "File is not a PDF"; 6 wrong passwords -> 401 x5 then
  429, the correct password while locked -> 429; no .part left; the
  throwaway password found 0 times in the console log and app.log; live
  fingerprint identical; 1842 tests
- /upload auth order: a raw ASGI request without the password gets 401 with 0
  body reads (FastAPI parses declared body params before dependencies, so
  /upload declares none)
- CSRF probe (TestClient, no custom headers): POST /ingest/scan with text/plain
  or form-urlencoded -> 202 and a scan starts; POST /ingest and /query with
  either type -> 422; multipart POST /upload without X-Admin-Password -> 401,
  nothing written
- python-multipart reduces old-IE full paths ("C:\...\x.pdf",
  "\\server\share\x.pdf") to the base name before the app sees it (tested:
  saved as x.pdf inside the inbox); "../", "..\", "sub/", CON.pdf, .txt,
  "a.pdf:stream" -> 422
- Phase 12 Close: live n8n check (status.db mode=ro, cutoff 2026-11-29 17:25
  PKT = 12:25:00 UTC): 1 job after the cutoff, scan succeeded (created
  2026-11-29T12:25:33Z, error null); 6 job rows in total; 4 done documents
- Answer re-run 20261129-172816 (Phase 12 Close): 15/15 identical to
  20261129-154721 (outcomes, citations, token counts, answer texts): correct
  10, abstained 2, wrong 1, negatives 2/2; only wall times differ (median 0.96
  s, max 18.51 s)
- Coverage (Phase 12 Close, same command as Phase 11): lines 98.28%
  (3322/3380), branches 95.95% (735/766); api/admin 99.17% lines / 95.45%
  branches, api/documents 100% (no branches), api/limits 100% / 95.45%,
  api/upload 95.08% / 100%, path_redaction 90.48% / 100%
- 1842 pytest tests passing
- Phase 13 Step 0 (read-only, installed sources + in-process probe without
  lifespan): Starlette 1.10.0 StaticFiles / FileResponse use only anyio
  (aiofiles not installed, not needed); CORSMiddleware installed, no CORS
  configured (OPTIONS /query -> 405); TrustedHostMiddleware accepts
  "*.trycloudflare.com" (abc-def / a.b.trycloudflare.com allowed;
  trycloudflare.com, eviltrycloudflare.com, *.trycloudflare.com.evil.example
  refused) and the settings validator accepts it ("*" alone refused);
  ServerErrorMiddleware is always outermost (a 500 can never carry CORS
  headers); a CORS preflight asking for x-admin-password without it in
  allow_headers -> 400 "Disallowed CORS headers"; uvicorn 0.54 proxy headers
  are ON by default with FORWARDED_ALLOW_IPS 127.0.0.1,::1, so a LOCAL caller
  can set request.client.host via X-Forwarded-For; cloudflared and vercel CLI
  not installed; node 24.14.1, npm 11.11.0
- Phase 13 Step A (pytest, real web/ folder): GET /ui/ 200 text/html;
  /ui/app.js, /ui/js/api.js, /ui/config.js application/javascript (Windows
  mimetypes on this machine); /ui/styles.css text/css; GET / -> 307
  Location /ui/; /ui -> 307 to /ui/; /ui/nothing 404; bad Host on /ui/ and /
  -> 400; traversal (../, %2e%2e, %5c, js/../../, an absolute path, through
  the client and as decoded ASGI paths) never returns pyproject.toml (404);
  missing or non-folder RAG_WEB_DIR -> WebUiDirError from create_app; API
  routes, middleware order, docs-off, /health keys and the /query 422 shape
  unchanged; "/" not in the OpenAPI schema; no innerHTML / outerHTML /
  insertAdjacentHTML / document.write / eval / new Function / string
  setTimeout in web/ (scan proven to catch each one on samples); index.html
  assets relative, no external URL in the served files
- Phase 13 Step A node --test (Node 24.14.1 built-in runner, no packages,
  web/tests/api.test.mjs): 25 tests passing (resolveApiBase incl.
  localhost, 127.0.0.1, valid tunnel, http tunnel, trailing slash, path,
  port, evil host, *.trycloudflare.com.evil.example, upper case, missing
  param, null default; dedupeCitations; messageForStatus; parseErrorBody
  JSON / plain text / HTML / empty; checkQuestion; viewForAnswer)
- Phase 13 Step A staging (run 20261129-191001, real uvicorn, Lecture07
  copied from data/eval/corpus because the live inbox held 0 PDFs): GET /
  307 Location /ui/; /ui/ 200 text/html; /ui/app.js and /ui/js/api.js 200
  application/javascript; /ui/styles.css 200 text/css; --path-as-is
  traversal (../, %2e%2e, ..%5c) 404; Host evil.example -> 400 "Invalid host
  header"; POST /ingest Lecture07 -> job succeeded (done, moved 1); golden
  q05 -> answered citing Lecture07 p.4 and p.5 (26.2 s incl. Ollama cold
  load); golden q14 -> not_found (0.48 s). Per-file live fingerprint: only
  logs/app.log changed (shared staging/live log); every data file identical.
  The staging server was stopped by killing the background task (no
  "API stopped" line: not a clean shutdown)
- Coverage (Phase 13 Step A, Phase 11 command): lines 98.29% (3332/3390),
  branches 96.09% (738/768); api/app.py 100%
- 1882 pytest tests passing
- Phase 13 answer language attempt (prompt rule 6 "same language as the
  question", run 20261129-192847 vs baseline 20261129-172816): auto outcomes
  correct 11, wrong 0, abstained 2 (q01, q03), negatives 2/2, errors /
  invalid / truncated 0, lexical supported 11; only q12 changed outcome
  (hand label WRONG); answer texts changed on q02, q04, q07, q09, q11, q12,
  q13; q12 became Roman Urdu (13 hits, 26 -> 65 completion tokens, cites
  SVM notes p.34 + p.20); median wall 1.15 s, max 3.03 s. Probes 20261129-
  192936: P1 "how we use svm" Roman Urdu (20 hits), P2 "what is k in knn"
  English ("K = number of nearest neighbors"), P3 "how does k-means choose
  the clusters" Roman Urdu (5 hits), P4 "SVM kya hai?" Roman Urdu (5 hits,
  report only). Roman Urdu flag on the BASELINE golden answers: 0 flagged
  (every answered reply 0 hits). Live data per-file fingerprint identical
  before/after (23 entries)
- scripts/roman_urdu_flag.py: >= 3 whole-word, case-insensitive hits from the
  pre-registered 17-word list (repeats count; letters, digits and "_" are
  word characters), tests/test_roman_urdu_flag.py
- 1896 pytest tests passing (after the FAIL restore of answering.py and
  tests/test_answering.py; 1899 with the rule-6 tests during the attempt)
- Phase 13 Step B1 (pytest + node, no browser): /ui/*.js and .mjs served as
  text/javascript and styles.css as text/css, also when the registry mapping
  is broken on purpose (mimetypes .js/.css -> text/plain before create_app);
  styles.css holds exactly the 7 palette hex values, only inside :root, no
  rgb/hsl/named colours; WCAG contrast >= 4.5 for ink, charcoal, graphite on
  paper and white and for white on ink and charcoal; stone (3.2:1 on paper)
  never used as a text colour; prefers-reduced-motion rule present; the mic
  button and voice note are hidden in the HTML (shown only by JS);
  localStorage / sessionStorage / document.cookie banned in web/ (scan
  proven on samples). node --test: 47 tests (keyAction every branch,
  speechErrorMessage every code + unknown, getSpeechRecognition,
  appendTranscript, splitAnswerWithMarkers incl. repeated source, two S
  numbers on one file + page, unknown S#, no markers, adjacent markers,
  start/end, comma groups)
- Phase 13 Step B1 check: live API was running on :8000 (not stopped, no
  staging): curl showed it already serves the new index.html, styles.css,
  app.js (byte-identical to the repo) and js/api.js; .js still
  application/javascript there (needs a restart for the MIME fix); per-file
  live fingerprint identical before/after (23 entries)
- Coverage (Phase 13 Step B1, Phase 11 command): lines 98.29% (3336/3394),
  branches 96.09% (738/768); api/app.py 100%
- 1911 pytest tests passing; 47 node tests passing
- Phase 13 English post-check attempt (code later restored): golden run
  20261129-200531 identical to 20261129-172816 on 15/15 (outcomes, cited
  pages, completion tokens, answer texts; no retry); probes 20261129-200619:
  P1 retried and the retry used (first 16 hits -> final 0 hits, cites p.1,
  p.7, p.29, p.31; hand label UNFAITHFUL), N1 retried but the retry was
  bad_citations (S6 of 5 sources) -> first answer kept (9 hits), P2, P3, N2,
  N3 English without retry, N4 no_citations (2 hits, not retried), N5 Roman
  Urdu with 1 hit (not flagged); P1 retry cost 2.90 s total vs ~0.5-1.3 s per
  probe without retry; the retry code had 1942 pytest tests passing (incl.
  tests/test_english_retry.py, deleted with the restore). Live data per-file
  fingerprint identical before/after (23 entries)
- Small-talk gate (pytest, TestClient, stub model, mocked Ollama): every
  phrase of the 6 categories -> its category (also upper case + "!");
  hellooo / salaaam / shukriyaa, "Hello!!", "salam" + emoji, filler words
  ("hello bhai", "hi there", "shukriya ji"), priority ("hi how are you" ->
  how_are_you, "hello thanks" -> thanks); 11 RAG questions from the task
  (e.g. "hello, what is svm", "help me understand k-means", "SVM kya hai?",
  "thanks, now explain knn") and a 61-character greeting string -> not small
  talk; all 15 golden questions are not small talk AND strip_leading_greeting
  leaves them unchanged (so golden answers cannot change; no LLM run);
  /query small talk -> status smalltalk, answer_question and Ollama never
  called (spies), also with 0 done documents; "hello, what is svm" ->
  retrieval receives "what is svm"; logs hold only the category / "leading
  greeting stripped". No cross-category collisions after normalization
  (COLLISIONS == ()); "ji" / "jee" are both filler words and ack phrases
  (phrases are matched before fillers, so "ji" alone = ack). node: 50 tests.
  Live API not touched (old code until restart); per-file fingerprint
  identical (23 entries)
- Coverage (small-talk handler, Phase 11 command): lines 98.28% (3431/3491),
  branches 96.04% (776/808); smalltalk.py 96% (the collision branch is never
  taken with the current lists; non-str input to strip_leading_greeting
  untested); api/app.py 100%
- 2170 pytest tests passing; 50 node tests passing
- Phase 13 Step B2 browser check by the user (2026-11-30, staging on 8000,
  live API stopped by the user): unlock, upload Neural_Networks_Guide.pdf ->
  done, 36 chunks, table refresh and a query all worked. Two layout bugs in
  the screenshot: (1) the 6-column documents table was too wide for the
  right column (file names broke every 3 characters, an empty ERROR column
  took space); (2) admin content (LOCK, UPLOAD, REFRESH, the table) ran past
  the card's right border. Fixed: the table became a stacked list (<ul>, one
  <li> per document: name + badge, "N chunks · N attempts · date time",
  error line only when present; names use overflow-wrap: break-word, never
  anywhere) and min-width: 0 on the grid children (.layout > *) and on
  everything inside the admin card (+ max-width: 100%), admin rows wrap
  (flex-wrap). pytest checks these CSS rules; the visual result in a browser
  is not re-checked yet
- Phase 13 Step B2 staging on 127.0.0.1:8001 next to the running live API
  (run 20261130-015712, throwaway password + scrypt hash only in memory and
  in the staging child's environment, never in a file): ready after 9.9 s;
  /ui/js/admin.js 200 text/javascript; /ui/ holds the documents list;
  /documents without header 401 "Invalid admin password", with header 200
  (0 documents); POST /upload of an in-memory copy of Lecture07 -> 202 with a
  job_id -> /status succeeded after 2 polls (3.0 s), file outcome done ->
  /documents: Lecture07_DecisionTrees.pdf done, 17 chunks, 1 attempt;
  password and hash found 0 times in the staging console and in app.log.
  Stop: CTRL_BREAK_EVENT to the launcher's process group: uvicorn shut down
  cleanly ("Shutting down", "API stopped: HTTP client closed", "Application
  shutdown complete", "Finished server process"); the launcher itself exited
  with 0xC000013A (STATUS_CONTROL_C_EXIT). Per-file live fingerprint: only
  logs/app.log changed (shared staging/live log); every data file identical
- node: 74 tests (24 admin helper tests incl. documentMetaText); pytest:
  2209 passing; coverage unchanged (lines 98.28%, branches 96.04%; no Python
  change in Step B2)
- Phase 13 Step C1 (pytest, TestClient; tunnel simulated with Host
  abc-def.trycloudflare.com + cf-ray + cf-connecting-ip): is_local_request
  true only for 127.0.0.1 / localhost (any case, any port) without proxy
  headers; each of the 8 proxy headers (also empty, also upper case) makes a
  local Host remote; tunnel Host without cf-* headers, [::1], 0.0.0.0,
  127.0.0.2, testserver, evil hosts, a missing or repeated Host -> remote;
  request.client 127.0.0.1 ignored. Remote: 17 non-public method/path pairs
  (incl. /, /ui/*, /documents, /upload, /ingest*, /status/*, /docs, HEAD
  /health, /query/ with a slash) -> 404 {"detail": "Not Found"} with one log
  line "Refused remote request: <METHOD> '<path>'" (no query string); 10
  remote wrong admin passwords -> limiter failure_count 0, not locked; remote
  /ingest/scan creates no job; remote /upload reads 0 body bytes and writes
  nothing; remote POST /query answers; remote /health = {"status": ...} only
  (also "degraded"); local routes and /health unchanged (all 2209 earlier
  tests pass after TestClient defaults to Host 127.0.0.1). CORS: off by
  default (no ACAO anywhere, preflight reaches the route -> 405); with an
  origin: preflight 200 + ACAO, max-age 600, no credentials header, other
  origin 400 without ACAO, x-admin-password asked -> 400 "Disallowed CORS
  headers", gate 404s carry ACAO for the allowed origin; 9 invalid origin
  settings refused. Limits: 3rd concurrent /query -> 429 {"detail": "Server
  busy, try again shortly"} + Retry-After 5 while small talk still answers;
  slots released after 504 and 500; fake clock: 21st remote query in the
  window -> 429 Retry-After 40, local and small-talk queries not counted, a
  slot frees after 60 s; a busy refusal uses no window slot; 429 bodies never
  contain the question. git diff on answering.py / retrieval.py /
  ingestion.py empty
- Phase 13 Step C1 staging (127.0.0.1:8001 next to the running live API, run
  20261130-022515; RAG_API_ALLOWED_HOSTS with *.trycloudflare.com and
  RAG_API_CORS_ORIGINS ["https://example.vercel.app"] only in the staging
  child env): simulated tunnel (Host abc.trycloudflare.com + CF-Ray +
  CF-Connecting-IP) /documents (also with a password header), /ui/, /,
  /ingest/scan, /upload -> 404 {"detail":"Not Found"}; /health ->
  {"status":"ok"}; /query small talk and an empty-store question -> 200;
  preflight from https://example.vercel.app -> 200 + ACAO, from
  https://evil.example -> 400 without ACAO, asking x-admin-password -> 400
  "Disallowed CORS headers" (Starlette still adds ACAO for the allowed
  origin; the browser blocks because the header is not allowed); Host
  evil.example + CF-Ray -> 400 "Invalid host header". Local: /health full
  keys, /ui/ 200, / 307, /documents 401 (the staging process read an admin
  hash from .env: the hash was removed only from the child env), /query
  small talk 200, /ingest/scan 202. 6 "Refused remote request" log lines.
  Stop: CTRL_BREAK -> uvicorn shut down cleanly (all four shutdown lines),
  launcher exit 0xC000013A. Per-file live fingerprint: only logs/app.log
  changed
- Coverage (Phase 13 Step C1, Phase 11 command): lines 98.30% (3584/3646),
  branches 96.13% (819/852); api/app.py 100%, api/query_limits.py 100%,
  api/exposure.py 96% (websocket refusal branch untested: the app has no
  websocket routes)
- 2309 pytest tests passing; 74 node tests passing
- Phase 13 Step C2 Part 1 (real quick tunnel, cloudflared 2026.11.2 via its
  full path "C:\Program Files (x86)\cloudflared\cloudflared.exe", to a
  scratch stdlib header-echo server on 127.0.0.1:8002; GET /anything through
  the tunnel): header NAMES received (values not recorded except Host): Host
  = the random <words>.trycloudflare.com tunnel host (NOT 127.0.0.1),
  User-Agent, Accept, Accept-Encoding, Cdn-Loop, Cf-Connecting-Ip, Cf-Ew-Via,
  Cf-Ipcountry, Cf-Ray, Cf-Visitor, Cf-Warp-Tag-Id, Cf-Worker, Connection,
  X-Forwarded-For, X-Forwarded-Proto. Of the gate's 8 PROXY_HEADERS present:
  cdn-loop, cf-connecting-ip, cf-ipcountry, cf-ray, cf-visitor,
  x-forwarded-for; absent: forwarded, x-forwarded-host.
  is_local_request(that request) = False (REMOTE), on the Host alone and on
  the headers alone. cloudflared exit 0 after CTRL_BREAK; echo server
  shutdown(); port 8002 free afterwards
- Phase 13 Step C2 Part 2 (staging run 20261130-023954 on 127.0.0.1:8001,
  Lecture07 copied from data/eval/corpus; child env only:
  RAG_API_ALLOWED_HOSTS incl. *.trycloudflare.com, RAG_API_CORS_ORIGINS
  ["https://example.vercel.app"], RAG_PUBLIC_QUERY_PER_MINUTE=3): local scan
  succeeded (done 1). Through a REAL quick tunnel to 8001: GET /health ->
  200 {"status": "ok"} only; POST /query "hello" -> smalltalk; golden q05 ->
  answered citing Lecture07 p.4 and p.5, 18.37 s wall (server total 18.29 s;
  likely an Ollama cold load, not measured separately); GET /documents, GET
  /ui/, GET /, POST /ingest/scan, POST /upload, GET /status/<scan job id> ->
  404 {"detail":"Not Found"}; 10 x GET /documents with a wrong
  X-Admin-Password -> 10 x 404, then a LOCAL /documents with the wrong
  password -> 401 (not 429: no lockout from remote); preflight OPTIONS
  /query from https://example.vercel.app -> 200 with ACAO, from
  https://evil.example -> 400 without ACAO; after q05's slot left the window,
  4 real questions in a row -> 200, 200, 200, then 429 "Server busy, try
  again shortly" with Retry-After 53; no response echoed a question.
  app.log (82 new lines): 16 "Refused remote request" lines (GET '/', GET
  '/documents', GET '/status/<id>', GET '/ui/', POST '/ingest/scan', POST
  '/upload'); no question text, no password value, no tunnel host and no
  non-loopback IPv4 address in app.log. Stops: cloudflared CTRL_BREAK ->
  exit 0; staging launcher CTRL_BREAK -> uvicorn clean shutdown (all four
  lines), launcher exit 0xC000013A. Per-file live fingerprint: only
  logs/app.log changed; live API on 8000 untouched
- Phase 13 Step C2 finding: uvicorn's CONSOLE access log (not app.log)
  records the X-Forwarded-For address of every tunnel request as the client
  (25 access lines with a non-loopback client in this run), because uvicorn
  trusts proxy headers from 127.0.0.1 by default; the cloudflared logs hold
  addresses too (5 per run, not identified). The scratch console and tunnel
  logs were deleted without printing any address. Not changed in C2 (no
  code change in scope); candidate for public mode: uvicorn --no-access-log
  or --no-proxy-headers (Step D1 chose --no-proxy-headers, see below)
- Phase 13 Step D1 (pytest): web/vercel.json is valid JSON with $schema,
  "framework": null and exactly one rule for "/(.*)" with exactly four
  headers (CSP = the index.html meta policy + frame-ancestors 'none';
  X-Content-Type-Options nosniff; Referrer-Policy no-referrer;
  Permissions-Policy microphone=(self) and every other listed feature ());
  no functions / builds / rewrites; web/.vercelignore excludes tests/ and
  none of the served files; every asset and module import of index.html
  resolves inside web/ (styles.css, app.js, config.js, js/api.js,
  js/admin.js; no tests/ file needed). scripts/run_tunnel.py (64 tests incl.
  the staging --no-proxy-headers flag tests, fake process and probe, no
  network): extract_tunnel_url accepts only https://<hyphenated
  words>.trycloudflare.com (not api.trycloudflare.com, http, upper case or a
  longer host); port 1024-65535 and https vercel URL validation (exit 2);
  host pre-check decision (ok / unreachable -> exit 1 / hosts_refused ->
  prints the .env line, exit 2 / unexpected -> warning); share link
  "<vercel>/?api=<tunnel>"; error lines printed with IPv4/IPv6 masked,
  timestamps kept; no other cloudflared line printed; 60 s URL timeout ->
  exit 1; cloudflared ending by itself -> exit 1; Ctrl+C -> waits for
  cloudflared (terminate after 15 s) -> exit 0; the script writes no file
- Phase 13 Step D1 check (staging run 20261130-025222 on 127.0.0.1:8001,
  new launcher flag serve --no-proxy-headers, public child env): the uvicorn
  command carried --no-proxy-headers; scripts/run_tunnel.py --port 8001
  --vercel-url https://example.vercel.app printed only "Tunnel URL: https://
  <words>.trycloudflare.com", "Share this link: https://example.vercel.app/
  ?api=https://<words>.trycloudflare.com" and the hint (no cloudflared
  line); through the printed URL /health -> {"status":"ok"}, /query hello ->
  smalltalk, /documents -> 404; local /health full. Staging console: 7
  access-log lines, all client 127.0.0.1, 0 non-loopback addresses anywhere
  (C2 without the flag: 25). Stops: CTRL_BREAK to run_tunnel.py's process
  group -> "Stopping the tunnel..." / "Tunnel stopped." exit 0, no
  cloudflared process left; staging launcher CTRL_BREAK -> uvicorn clean
  shutdown, launcher 0xC000013A; console log deleted. Per-file live
  fingerprint: only logs/app.log changed (live API was not running)
- 2382 pytest tests passing; 74 node tests passing; coverage unchanged
  (lines 98.30%, branches 96.13%: src/ untouched in Step D1)

## Not yet verified / incomplete
- Real log rotation at ~1 MB
- ERROR status on a real locked/unreadable file (only simulated)
- Memory use when hashing very large files
- OCR itself (Phase 13)
- Ligatures and invisible-character rules on real PDF data (no real PDF contained
  any yet; unit tests only)
- Whether the 400/80 and 800/120 MRR differences are more than noise (13 answerable
  questions; a one-rank move on one question changes MRR by up to 0.04)
- Denser PDFs may exceed 256 tokens at 600 chars (worst ~2.4 chars/token seen)
- HF model download on a fresh machine / behind a proxy
- Over-limit WARNING on real data (stub only; no real chunk > 256)
- mypy / Protocol conformance of the real SentenceTransformer
- Embedding memory use and batch sizes other than 32
- local_files_only on a machine with no cache (only an uncached model name tested)
- Real model load through Settings with the new .env (flag proven at function level)
- Chroma batches larger than get_max_batch_size() = 5461 (batching logic tested with
  small limits only)
- Concurrent writers to the same store (single process assumed)
- SQLite under concurrent writers (a held exclusive lock was exercised on
  staging in Phase 12 Step A: the 5 s busy timeout ran out -> 500; two real
  writers never)
- A possible figure/table area on research paper page 3 (line-level column switches)
- retrieve() and build_retrieval_context() on real data (real model, real stores):
  tests use tmp stores and a stub model only; no real evaluation run yet (Step 2)
- scripts/list_doc_ids.py on the real PDFs (tests only)
- $in filter speed / limits with many done doc_ids (probe had 3 documents)
- Real Ollama 404 (model missing), timeout and server-down paths (mock tests only)
- Whether q03's answer chunk (LACE p.2 "Pipeline" paragraph) was among the
  retrieved chunks (page-level check only)
- Faithfulness of answers: automatic lexical check (numbers + matched facts in
  the cited chunks, union) since Phase 11; meaning-level faithfulness still
  manual
- llama3.2:3b on documents or questions beyond the 15-question golden set
- Ollama total duration per question (rag_smoke.py does not print it)
- Concurrent encode under load (only 3 queries during one scan tested)
- Cause of the ~25-49 s startups seen only inside Claude Code processes
- Skip branch (already_running) in n8n: reported by the user, no screenshot
  evidence
- Cause of the 10.189 s Start scan (retry likely while the server was
  starting) and of the 22.61 s live startup (~21 s before the model load line)
- Faithfulness of the go-live citations Phase8 p.11, SVM notes p.32 and LACE
  p.1 (page content not manually checked)
- /extract (glossary) endpoint: not built (Phase 10 PARTIAL)
- Glossary definition faithfulness: not checkable mechanically (check_items
  proves the evidence is page text containing the term, not that it defines it)
- Larger models for structured extraction: not tried
- Per-sentence citation support (the lexical check uses the union of the
  cited chunks); NLI-based check not tried
- Evaluator on a larger or independent golden set (13 answerable questions,
  only 1 wrong example, facts written by the project authors)
- Answer determinism beyond one re-run (Phase 12 Close made it two: both 15/15
  identical)
- Coverage of scripts/ (not measured)
- 413 on a real large /upload (pytest only)
- Job pruning with real old rows (pytest with a fake clock only; staging runs
  had nothing older than 7 days)
- 409 on a real server (pytest only; on staging the first upload had already
  moved to processed/, so the same name was accepted)
- The web UI in a real browser (rendering, layout, narrow-screen stacking,
  Thinking... state, error messages): pending the user's browser check
  (Phase 13 Step A); app.js DOM code has no automated test (node tests cover
  the pure helpers in js/api.js only)
- The 130 s client timeout and the network-failure message in a browser
  (logic unit-tested only)
- Phase 13 Step B1 in real browsers (pending the user's check): the
  monochrome layout, Enter / Shift+Enter / IME behaviour, superscript
  markers, voice input in Chrome / Edge (permission prompt, interim text,
  stop button, each error message), the mic hidden in Firefox (no Web Speech
  API), mobile browsers, prefers-reduced-motion; the live API still served
  .js as application/javascript until it is restarted (MIME fix is applied
  in create_app)
- Phase 13 Step B2: Lock / session lock after a server restart and the
  10-minute poll limit not tried in a browser (layout re-check done)
- Phase 13 Step C2 not verified: Cloudflare's own origin timeout vs the
  120 s LLM timeout (a 524 is expected for very slow answers; not tested);
  the real Vercel origin (Step D; CORS was tested with the placeholder
  https://example.vercel.app); a phone on a mobile network (user, optional);
  the local-browser CSRF on POST /ingest/scan stays open; the per-minute
  window is global, so one visitor can use up the limit for everyone
- CSP meta tag in index.html (connect-src 'self' https://*.trycloudflare.com)
  not checked in a browser
- Clean shutdown of the Step A staging run (stopped by killing the task)

## Files and responsibilities
- AGENTS.md / CLAUDE.md: agent rules (CLAUDE.md imports AGENTS.md)
- pyproject.toml: package metadata and dependencies
- src/rag_pipeline/config.py: Settings + get_settings()
- src/rag_pipeline/logging_config.py: setup_logging()
- src/rag_pipeline/extraction.py: extract_pdf, compute_doc_id, compute_file_doc_id, PdfExtractionError
- src/rag_pipeline/inbox.py: scan_inbox, ScanStatus, InboxScanResult, InboxScanError
- src/rag_pipeline/cleaning.py: clean_page_text, clean_pages, CleanedPage;
  remove_repeated_headers_footers, HeaderFooterResult, RepeatedKey, KeyKind
- src/rag_pipeline/chunking.py: chunk_pages, TextChunk
- src/rag_pipeline/config.py also holds chunk_size / chunk_overlap (MIN_CHUNK_SIZE = 100)
- src/rag_pipeline/preparation.py: prepare_document, PreparedDocument, DocumentChunk
- src/rag_pipeline/embeddings.py: load_embedding_model, count_tokens, embed_chunks,
  embed_query, ChunkEmbeddings, EmbeddingModel, EmbeddingError
- src/rag_pipeline/config.py also holds embedding_model_name, embedding_batch_size,
  embedding_local_files_only, chroma_path, chroma_collection_name, status_db_path,
  max_ingest_attempts
- src/rag_pipeline/vector_store.py: open_collection, replace_document_chunks,
  count_document_chunks, query_by_embedding, RetrievedChunk, VectorStoreError,
  CollectionNotFoundError
- src/rag_pipeline/status_db.py: StatusStore (initialize, register_document,
  mark_processing/done/needs_ocr/failed, get_document, list_documents,
  known_doc_ids, recover_interrupted), DocumentRecord, DocumentStatus, StatusStoreError
- src/rag_pipeline/ingestion.py: build_ingest_context, ingest_document, IngestContext,
  IngestResult, IngestOutcome, IngestionError, IngestionSetupError
- src/rag_pipeline/inbox_ingestion.py: ingest_inbox, destination_for, safe_move,
  DestinationFolders, InboxRunReport, FileMove, LeftInInbox, MoveFailure
- src/rag_pipeline/config.py also holds needs_ocr_dir
- src/rag_pipeline/retrieval.py: build_retrieval_context, retrieve, done_doc_ids,
  RetrievalContext, RetrievalError
- src/rag_pipeline/evaluation.py: load_golden_set, first_relevant_rank, hit_at_k,
  mrr_at_k, GoldenQuestion, ExpectedSource, GoldenSetError, DOC_ID_PATTERN
- eval/golden_set.example.jsonl: 2 FAKE example lines (answerable + negative)
- eval/golden_set.jsonl: verified golden evaluation set (15 questions)
- scripts/list_doc_ids.py: filename<TAB>doc_id for every *.pdf in a folder (read-only)
- src/rag_pipeline/evaluation.py also holds evaluate, EvaluationResult, QuestionResult,
  MetricSummary, SimilaritySummary, RetrievedHit, RetrieveFn, DEFAULT_KS, TOP_SHOWN
- scripts/run_eval.py: copy inbox -> data/eval/corpus (once), build/reuse
  data/eval/stores/<config>/ (chroma + status.db + manifest.json), check golden
  doc_ids done, score via build_retrieval_context + retrieve, write
  eval/results/<date>_<config>.json, print ASCII summary
- eval/results/2026-11-23_all-minilm-l6-v2_600_120.json: baseline result (tracked)
- scripts/compare_eval.py: BASE.json OTHER.json [...] -> metrics with deltas, rank
  changes, outside-top-5 flags, similarity, decision rule check (ASCII)
- data/eval/ (git-ignored): corpus copy + eval stores
- tests/: conftest.py, test_config.py, test_logging_config.py, test_extraction.py, test_inbox.py,
  test_cleaning.py, test_headers_footers.py, test_chunking.py, test_preparation.py,
  test_embeddings.py, test_vector_store.py, test_status_db.py, test_ingestion.py,
  test_inbox_ingestion.py, test_retrieval.py, test_evaluation.py, test_list_doc_ids.py
- .env.example: settings template
- .env (local, git-ignored): only overrides (RAG_EMBEDDING_LOCAL_FILES_ONLY=true)
- scripts/measure_chunk_tokens.py: one-off token measurement (reused in Phase 6)
- scripts/chroma_spike.py: Chroma API verification spike (temp dir, fake
  vectors; rerun after chromadb upgrades; k = known Windows lock limitation)
- scripts/vector_store_smoke.py: real end-to-end store/query check on the inbox PDFs
  (temp store, never data/chroma)
- scripts/ingestion_smoke.py: real ingest_document run (twice) on the inbox PDFs plus
  query (temp Chroma + SQLite, never data/chroma or data/status.db; no file moves)
- scripts/inbox_smoke.py: real ingest_inbox run (3 times) on a COPY of data/inbox in a
  temp dir, plus query; proves data/inbox unchanged
- src/rag_pipeline/llm.py: chat, check_ollama, build_chat_payload,
  parse_chat_response, strip_leaked_thinking, validate_messages, LLMResponse,
  LLMError, LLMUnavailableError, LLMModelNotFoundError, LLMTimeoutError,
  LLMResponseError
- src/rag_pipeline/answering.py: SYSTEM_PROMPT, NOT_FOUND_SENTINEL,
  NOT_FOUND_MESSAGE, build_rag_messages, build_user_message,
  neutralize_source_tags, find_citations, is_not_found, check_answer,
  AnswerStatus, CheckedAnswer, Citation, RagAnswer, sources_from_chunks,
  answer_question
- src/rag_pipeline/config.py also holds ollama_base_url, llm_model,
  llm_temperature, llm_num_ctx, llm_timeout_seconds, llm_max_answer_tokens,
  query_top_k
- scripts/llm_smoke.py: manual check_ollama + one chat (real Ollama)
- scripts/rag_smoke.py: manual golden-set RAG run on the eval store read path
  (sources with *EXPECTED*, LLM miss vs retrieval miss; no result file)
- scripts/llm_think_probe.py: diagnosis record of the granite thinking leak
- tests/test_llm.py, tests/test_answering.py, tests/test_answer_question.py
- src/rag_pipeline/api/__init__.py (builds nothing on import)
- src/rag_pipeline/api/app.py: create_app, lifespan, ApiState, models, routes
  /health, /ingest/scan, /ingest, /status/{job_id}, /query; QUERY_ERRORS
- src/rag_pipeline/api/jobs.py: _run_work, run_job, run_ingest_job,
  summary_from_report (local paths replaced by file names)
- src/rag_pipeline/api/validation.py: validate_inbox_filename,
  InboxFilenameError (422), InboxFileNotFoundError (404)
- src/rag_pipeline/inbox_ingestion.py also holds ingest_one_file (+ private _place,
  _destination_folders)
- src/rag_pipeline/status_db.py also holds jobs: JobKind, JobStatus, JobRecord,
  create_job_or_get_active, mark_job_*, get_job, get_active_job,
  recover_interrupted_jobs; schema v2 + _MIGRATIONS
- src/rag_pipeline/embeddings.py also holds apply_hf_runtime_env
  (api_host / api_port were removed from config.py in Phase 12 Step A)
- tests/test_api_app.py, tests/test_api_jobs.py, tests/test_api_ingest.py,
  tests/test_api_validation.py, tests/test_api_query.py,
  tests/test_inbox_one_file.py, tests/test_status_db_jobs.py
- scripts/run_api_staging.py: prepare (timestamped data/staging/<run>/, copy2,
  never overwrite/delete) and serve (RAG_* overrides, safety exit 2,
  --print-only, --port: plain integer 1024-65535, default 8000, host always
  127.0.0.1, anything else exit 2 before any other step; --print-only shows
  "Listening on: http://127.0.0.1:<port>"); tests/test_run_api_staging.py
- n8n/workflows/rag_ingest_scheduled.json: workflow "RAG ingest (scheduled)";
  n8n/README.md (import, rules, daily run commands); tests/test_n8n_workflow.py
- n8n/reference/: local UI exports only (git-ignored)
- src/rag_pipeline/structured_output.py: grammar_schema, call_structured,
  StructuredResult, StructuredStatus, InvalidReason, StructuredChatFn,
  CONSTRAINT_KEYWORDS
- src/rag_pipeline/glossary.py: GlossaryItemOut / GlossaryOutput models,
  GLOSSARY_SYSTEM_PROMPT, build_glossary_messages, source_block, normalize,
  check_items, extract_page_glossary, GlossaryStatus, RejectionReason,
  GlossaryItem, GlossaryResult, GlossaryError (DocumentNotFoundError,
  DocumentNotReadyError, PageNotFoundError)
- src/rag_pipeline/vector_store.py also holds PageChunk, get_page_chunks;
  src/rag_pipeline/llm.py also holds validate_format, validate_num_predict,
  ChatFormat; src/rag_pipeline/config.py also holds llm_max_extraction_tokens
  (768)
- scripts/glossary_smoke.py: pages (page menu) / run (glossary per page,
  --repeat), eval store only (live paths refused, exit 2), JSON results in
  data/eval/glossary_runs/ (git-ignored)
- tests/test_structured_output.py, tests/test_glossary.py,
  tests/test_glossary_smoke.py
- src/rag_pipeline/answer_eval.py: AnswerOutcome, classify_answer,
  lexical_citation_check
- src/rag_pipeline/evaluation.py also holds expected_facts parsing,
  normalize_match_text, fact_matches, FactGroupMatch, match_fact_groups
- src/rag_pipeline/answering.py: RagAnswer.source_texts (repr=False, not in
  the API response)
- src/rag_pipeline/preparation.py also holds validate_chunk_values
- scripts/check_expected_facts.py, scripts/run_answer_eval.py,
  scripts/compare_answer_labels.py
- eval/results/answers/: answer result files + hand labels (tracked);
  data/eval/answer_runs/<ts>/: store copy + answers.jsonl (git-ignored)
- docs/EVALUATION.md: final evaluation report
- tests/test_expected_facts.py, test_check_expected_facts.py,
  test_answer_eval.py, test_run_answer_eval.py, test_compare_answer_labels.py
- src/rag_pipeline/api/app.py also holds handle_unexpected_error (500),
  handle_validation_error (one 422 shape), ValidationErrorResponse,
  OLLAMA_HEALTH_ERRORS, HEALTH_CHECK_TIMEOUT_SECONDS (5.0), the middleware
  order, the admin guard, routes /documents and /upload
- src/rag_pipeline/api/limits.py: BodySizeLimitMiddleware (pure ASGI, per-path
  limits), parse_content_length, BodyTooLargeError (413),
  InvalidContentLengthError (400)
- src/rag_pipeline/api/admin.py: scrypt hash format (parse_password_hash,
  make_password_hash, verify_password), AttemptLimiter, AdminGuard,
  build_admin_guard, require_admin (X-Admin-Password)
- src/rag_pipeline/api/documents.py: GET /documents (DocumentItem,
  DocumentsResponse, documents_newest_first)
- src/rag_pipeline/api/upload.py: POST /upload (save_upload via <uuid4>.part,
  UploadResponse, upload_body_limit), remove_stale_part_files
- src/rag_pipeline/api/jobs.py also holds job_error_message, prune_old_jobs
- src/rag_pipeline/path_redaction.py: path_variants, replace_paths (moved from
  api/jobs.py; used for job summaries and documents.error_message)
- src/rag_pipeline/extraction.py also holds PdfTooLargeError,
  PdfTooManyPagesError (max_bytes / max_pages keywords of extract_pdf)
- src/rag_pipeline/status_db.py also holds prune_finished_jobs, current_time
- src/rag_pipeline/config.py also holds api_max_body_bytes, api_docs_enabled,
  api_allowed_hosts, admin_password_hash, max_pdf_bytes, max_pdf_pages,
  job_retention_days
- src/rag_pipeline/llm.py check_ollama also takes a timeout keyword
- scripts/make_admin_hash.py: getpass twice, >= 12 characters, prints only the
  RAG_ADMIN_PASSWORD_HASH line, writes no file
- tests/test_api_hardening.py, test_api_limits.py, test_pdf_limits.py,
  test_jobs_retention.py, test_api_admin.py, test_api_upload.py
- eval/results/answers/20261129-172816_all-minilm-l6-v2_600_120_llama3-2-3b.json:
  Phase 12 Close regression run
- src/rag_pipeline/config.py also holds web_dir (RAG_WEB_DIR, default web,
  resolved under project root)
- src/rag_pipeline/api/app.py also holds UI_PATH ("/ui"), WebUiDirError,
  root_redirect (GET / -> 307 /ui/) and the StaticFiles mount
- web/: index.html (layout, CSP meta, inline mic SVG), styles.css
  (monochrome palette, system serif + sans), app.js (ES module, query panel
  DOM, Enter handling, voice input, marker rendering), js/api.js (pure
  helpers: resolveApiBase, isTunnelOrigin, dedupeCitations, citationLabel,
  messageForStatus, parseErrorBody, checkQuestion, viewForAnswer,
  formatSeconds, keyAction, speechErrorMessage, getSpeechRecognition,
  appendTranscript, splitAnswerWithMarkers), config.js (DEFAULT_API_BASE =
  null only), tests/api.test.mjs + tests/interaction.test.mjs (node --test)
- tests/test_api_web.py
- web/js/admin.js (admin panel helpers, no DOM), web/tests/admin.test.mjs
- web/vercel.json, web/.vercelignore (Vercel static config); tests/test_web_deploy.py
- scripts/run_tunnel.py (quick tunnel + share link), tests/test_run_tunnel.py
- docs/PUBLIC_MODE.md (public-mode start, stop, .env lines, n8n note)
- src/rag_pipeline/api/exposure.py: is_local_request, hostname_from_host_header,
  is_remote, ExposureGateMiddleware, PROXY_HEADERS, PUBLIC_ROUTES,
  REMOTE_SCOPE_KEY; src/rag_pipeline/api/query_limits.py: ConcurrencyLimit,
  SlidingWindowLimit, BUSY; config.py also holds api_cors_origins,
  query_max_concurrent, public_query_per_minute (CORS_ORIGIN_PATTERN);
  tests/test_api_exposure.py; tests/conftest.py local_testclient fixture
- src/rag_pipeline/smalltalk.py: normalize, classify_smalltalk,
  strip_leading_greeting, PHRASES, FILLER_WORDS, REPLIES, PRIORITY,
  MAX_SMALLTALK_CHARS, COLLISIONS; src/rag_pipeline/api/app.py also holds
  QueryStatus and QueryResponse.smalltalk; tests/test_smalltalk.py
- scripts/roman_urdu_flag.py (roman_urdu_flag, flag_answers_file; CLI on an
  answers.jsonl), tests/test_roman_urdu_flag.py
- eval/results/answers/20261129-192847_all-minilm-l6-v2_600_120_llama3-2-3b.json
  (language attempt, golden) and
  eval/results/answers/20261129-192936_probes_all-minilm-l6-v2_600_120_llama3-2-3b.json
  (P1-P4 incl. answer text; made by a scratchpad script that uses
  run_answer_eval.copy_store / check_copied_manifest + answer_question)
- eval/results/answers/20261129-200531_all-minilm-l6-v2_600_120_llama3-2-3b.json
  (attempt 2, golden) and
  eval/results/answers/20261129-200619_probes_all-minilm-l6-v2_600_120_llama3-2-3b.json
  (attempt 2, 8 probes: first, retry and final answers, flags, citations and
  the cited source texts; made by a scratchpad script; the retry code that
  produced them was restored away, so these files hold fields such as
  language_retried that the current code does not produce)

## Key decisions
- Python 3.11 only; n8n 2.14.2 via npm -> FastAPI URL from n8n:
  http://127.0.0.1:8000 (localhost refused, verified 2026-11-27)
- PyMuPDF 2.x kept (bundles layout + 4llm, pulls numpy and onnxruntime); AGPL license noted
- Document needs_ocr only when no page has text (blank pages do not block a document)
- Duplicate detection by hashing BEFORE extraction; scan never moves or deletes files
- Duplicate "original" = first file in case-insensitive filename order
- known_doc_ids parameter is the hook for the SQLite lookup in Phase 5
- Settings precedence: environment variable > .env > code default
- NFC not NFKC (NFKC turns x² into x2)
- NFC runs after character removals (required for idempotency)
- ZWJ/ZWNJ kept (emoji sequences; ZWNJ meaningful in Urdu/Persian)
- Indentation and space runs collapsed; ASCII-art alignment lost (accepted,
  raw text still available from extraction)
- Hyphen join only when lowercase on both sides; compound words like
  self-esteem may be wrongly joined (accepted)
- CleanedPage.has_text is a computed property
- Header/footer removal is document-level, kept as a separate step
- Two key kinds (EXACT / PAGE_NUMBER) to avoid deleting slide titles like "Step 1";
  trade-offs: varying "Chapter N" headers kept, a lone "3.2" or year on >= 50% of
  edge lines may be removed; function is designed to run once (not idempotent)
- Chunk size/overlap in characters (originally 800/120, ~200 tokens estimated;
  replaced in Phase 4 Step 1 by 600/120 from real token measurements, see below)
- Page-aware chunks (never cross pages) for clean page citations
- Recursive unit splitting: paragraph -> line -> sentence -> word -> hard cut
- Sentence/word-aligned overlap inside the last chunk_overlap characters
- chunk_pages() allows chunk_size >= 1 (small test sizes); Settings require >= 100
- filename stored as basename only (files move inbox -> processed; doc_id is the identity)
- Deterministic chunk_id "{doc_id}:{chunk_index}" for idempotent upsert in Phase 5
- Chunk metadata is flat primitives (str/int) for the vector store
- needs_ocr is a normal result (0 chunks), not an error
- pages_without_text means "no text at extraction" (OCR candidates), not
  "empty after cleaning"
- Chunk settings recorded in PreparedDocument for reproducibility
- Embedding model all-MiniLM-L6-v2 (English docs and questions)
- chunk_size 600 / overlap 120 chars so all real chunks fit 256 tokens; final tuning
  on the golden set in Phase 6
- A chunk_size cap only affects the long tail of the token distribution, not the median
- Changing chunk settings changes what each chunk_id points to -> re-ingest must
  delete old chunks by doc_id before inserting (no orphan chunks)
- sentence-transformers pinned >=6.3,<7
- Embedding model passed in as a parameter (dependency injection, stub in tests)
- Lazy import of sentence_transformers keeps tests fast and download-free
- normalize_embeddings=True for both chunks and queries (scores comparable,
  threshold-ready for Phase 7)
- local_files_only passed to the SentenceTransformer constructor (not HF_HUB_OFFLINE,
  so it affects only this load); code default False (fresh machines can download),
  local .env sets true
- .env holds only overrides, never a copy of .env.example
- Over-limit chunks are embedded and warned, not split
- embed_chunks takes model_name from the caller because a loaded model does not keep
  its name
- numpy declared as a dependency because it is imported directly
- open_collection uses get_collection first and create_collection only on
  NotFoundError (no get_or_create_collection with metadata, which could hide a model
  mismatch); a mismatch raises, saved metadata is never overwritten
- replace_document_chunks validates everything before delete, then deletes by doc_id
  and upserts (add() would silently ignore existing ids)
- embeddings=None allowed only for zero chunks (needs_ocr documents need no model)
- Batch size = min(max_batch_size, client limit); client limit read from
  collection._client (private Chroma attribute, covered by tests)
- The legacy-embedding-function DeprecationWarning is suppressed only locally around
  the one configuration read in open_collection
- SQLite status: no file_hash column (doc_id IS the SHA-256 file hash); documents
  table only, jobs table in Phase 8
- State machine: new -> pending; pending | failed -> processing (attempts + 1, error
  cleared); processing -> done (chunk_count) | needs_ocr (0) | failed (error, max
  2000 chars); anything else raises and changes nothing
- Each transition is one literal conditional UPDATE (WHERE doc_id = ? AND status IN
  (...)) inside BEGIN IMMEDIATE; rowcount 0 -> error naming the current status
- known_doc_ids(max_attempts) = done, needs_ocr, processing, failed with attempts >=
  max; pending and failed below max are retried
- processing is skipped at runtime and recovered at startup: recover_interrupted()
  turns every processing row into failed ("interrupted: ..."), attempts unchanged
- register_document never resets an existing row (a renamed copy keeps the first
  filename and status)
- One short-lived connection per call, closed with contextlib.closing (Windows file
  locks); non-initialize calls open the file read-write via URI so a missing database
  is an error, not a silently created empty file
- Timestamps: UTC ISO 8601 with offset and microseconds; clock injectable for tests
- ingest_document catches Exception, never BaseException: ordinary errors end as
  failed; interrupts propagate and leave processing for startup recovery
- One result per document (IngestResult), not an exception, so a caller can continue
  with the next file; only StatusStoreError is re-raised (CRITICAL; the register is
  broken and continuing is unsafe)
- build_ingest_context is the only place that wires store, model and collection from
  settings; it runs recover_interrupted once and opens the collection with the
  loaded model's dimension and settings.embedding_model_name
- 0 chunks without needs_ocr -> failed "no chunks produced" (not done with 0 chunks)
- Skip before any work: done / needs_ocr ("already ingested"), processing ("in
  progress"), failed with attempts >= max ("attempts exhausted")
- Fixed order: Chroma replace before mark_done; a hashing failure registers nothing
  (no doc_id exists)
- The second hash inside prepare_document is compared with the registered doc_id
  (file changed during processing -> failed)
- prepare_document gets Settings.model_construct(chunk_size, chunk_overlap) (no env
  read; values validated by IngestContext)
- File placement follows the document's status, decided only by destination_for:
  done -> processed_dir; needs_ocr -> needs_ocr_dir; failed with attempts >= max ->
  failed_dir; failed below max, pending, processing -> stay in the inbox
- A duplicate copy follows its document's status (copy of a done doc -> processed)
- Name collision -> "stem (1).pdf", "stem (2).pdf", ...; never overwrite, never delete
  (check + rename that raises FileExistsError, next name on a race)
- A failed move is logged WARNING, reported, and leaves the status unchanged; the
  next run retries it (placement follows status), without re-ingestion
- ingest_inbox: NEW files ingested first, then every file with a doc_id placed;
  scan ERROR files stay and are reported; StatusStoreError propagates
- Retrieval returns only chunks of done documents: pre-filter inside Chroma
  (where doc_id $in done ids, so top_k is taken among allowed chunks), plus a
  post-check that raises if a non-done chunk ever comes back (filter regression)
- No done documents -> [] before embedding or querying (Chroma rejects an empty $in)
- query_by_embedding got an optional keyword doc_ids (None = unfiltered, as before)
  instead of a second query function; done ids come from the existing
  StatusStore.list_documents(DONE) (no new StatusStore method, no schema change)
- The read path never calls recover_interrupted (ingestion startup only) and never
  creates stores: build_retrieval_context requires the status db file, the Chroma
  folder and the collection to exist (RetrievalError "run ingestion first"); it opens
  the collection with open_collection(..., create=False) (keyword, default True keeps
  the ingestion behaviour); CollectionNotFoundError subclasses VectorStoreError
- retrieve(query, context, top_k): top_k is an explicit argument (no new setting yet)
- Golden set relevance is labelled per (doc_id, page), never chunk_id; matching on
  doc_id only (filename informational); expected [] = negative question
- hit_at_k / mrr_at_k take ranks of answerable questions only and raise ValueError on
  empty input (undefined metric, no misleading 0.0); negatives are excluded by the
  caller
- Golden set loader accepts a UTF-8 BOM (Windows PowerShell 5.1 writes one)
- Evaluation runs only on an isolated eval store (data/eval/stores/<config>/, own
  Chroma + status db), never on data/chroma / data/status.db; the corpus is a one-time
  copy of the inbox incl. scanned/invalid/password/duplicate files so the done-filter
  is exercised
- Store name <config> = <model slug>_<chunk_size>_<chunk_overlap>
  (all-minilm-l6-v2_600_120); manifest.json (model, dim, chunk values, corpus
  filename+doc_id, created_at) is written before ingestion; a mismatch is refused,
  never rebuilt in place (a different dim is refused by open_collection)
- The eval store is filled with build_ingest_context + ingest_document (real write
  path, no file moves) and read with build_retrieval_context + retrieve (real read
  path); evaluate() takes any retrieve callable, so metric logic is tested without
  a model
- A golden doc_id that is not done in the eval store stops the run (exit 1)
- MRR is reported at max(ks) = 10; hit@k for k in 1, 3, 5, 10; per-tag metrics for a
  tag without answerable questions are n/a (None), not 0
- Result files hold ids, filenames, pages, ranks, similarities, manifest and git
  commit + dirty flag; no question or chunk text; eval/results/ is tracked,
  data/eval/ is ignored
- A same-day re-run overwrites the result file and reports whether the results are
  identical to the previous file
- Chunk settings stay 600/120 (Step 3a rule outcome: 400/80 and 800/120 both failed
  the MRR condition; the differences are within noise for 13 answerable questions,
  and 600 keeps every measured chunk <= 256 tokens)
- Step 3b (multilingual embedding model) SKIPPED by user decision (2026-11-23).
  Reasons: the roman_urdu tag is not worse than overall at baseline (hit@5 1.000,
  MRR@10 0.750 vs 0.795); questions are asked in English and the notes keep technical
  terms in English; paraphrase-multilingual-MiniLM-L12-v2 has max_seq_length 128
  (truncation risk at 600 chars); multilingual-e5-small needs "query: " / "passage: "
  prefixes (a code change). Revisit if Roman Urdu documents grow, users ask in Roman
  Urdu, or the roman_urdu tag drops in a later eval run
- PRE-REGISTERED DECISION RULE (recorded 2026-11-23, before any Step 3 run): 600/120
  is replaced only if a config keeps hit@5 = 1.000, improves MRR@10 by >= 0.05, and
  drops no answerable question out of the top 5. Otherwise 600/120 stays (it keeps
  every measured chunk <= 256 tokens). scripts/compare_eval.py checks it mechanically
- run_eval.py dirty flag: any modified/staged/untracked file means dirty, except
  UNTRACKED files under eval/results/ (earlier result files)
- Ollama HTTP via httpx (declared), not the ollama Python package
- Default base URL http://127.0.0.1:11434 (measured ~2.2 s per connection
  with localhost on this machine); localhost still accepted
- Every chat sends stream false, think false, temperature 0, num_ctx 4096,
  num_predict 256 (single source: build_chat_payload); structured extraction
  (Phase 10) passes format (grammar schema) and num_predict 768 as keyword
  overrides, answer chats are unchanged
- think:false is not trusted: leaked reasoning up to the last "</think>" is
  stripped and flagged in the client (model-proof)
- Citation format [S#], sentinel NOT_FOUND (exact word, also as its own line;
  a NOT_FOUND line wins over citations); user-facing text
  "The answer was not found in the documents."
- No retrieved chunks -> NOT_FOUND without calling the LLM
- No similarity threshold before the LLM yet (negatives 0.22-0.25 vs lowest
  answerable 0.36 on 15 questions only; not validated)
- Prompt rule 5 "1 to 3 short sentences; add nothing not in the sources"
  (longer answers padded with unsupported claims)
- Default model llama3.2:3b BY JUDGMENT: pre-registered rule (0 errors,
  negatives 2/2, >= 11/13 ANSWERED+hit, median <= 15 s) FAILED condition 3
  (10/13); granite4.2:3b failed conditions 1 and 4. Model change -> rerun
  llm_smoke + rag_smoke + manual answer review
- Lesson: condition 3 counts an honest NOT_FOUND like a hallucination;
  Phase 11 metrics must separate correct / abstained / wrong
- API handlers are plain def (run in the threadpool); async def would block the
  event loop with the blocking pipeline calls
- One Uvicorn worker, one process, 127.0.0.1, run with --factory
- Ingest context built once in the lifespan; job recovery only at startup (in a
  request it would fail a live job)
- At most one active ingestion job of any kind (code + partial unique index);
  /ingest/scan returns the active job (202, already_running); /ingest -> 409
- Job "succeeded" = the job finished even if documents failed; "failed" = the job
  itself crashed; run_job catches Exception only; failure to record job state ->
  CRITICAL, never re-raised
- /ingest takes a plain file name already in the inbox (whitelist validation,
  resolved parent must be the inbox); invalid requests never create a job;
  error messages never echo the name or a path (uploads go through the separate
  admin-only /upload, Phase 12 Step C)
- /query answers fail closed: text only for answered; fixed message for
  not_found; null for no_citations/bad_citations/empty; "not found" is HTTP 200
- /query errors: RetrievalError 503, LLMUnavailable/ModelNotFound 503,
  LLMResponseError 502, LLMTimeoutError 504; ValueError NOT mapped (bug -> 500);
  question never logged or echoed
- Shared Ollama client passed via functools.partial(chat, client=...)
- HF env vars set in the process (apply_hf_runtime_env in load_embedding_model)
  before the model library import (.env is not exported to os.environ); with
  local_files_only this now also sets HF_HUB_OFFLINE=1 process-wide (the Phase 4
  note "not HF_HUB_OFFLINE" no longer holds alone)
- Routes via app.add_api_route (FastAPI 0.165 _IncludedRouter observation by
  Claude Code, not independently verified)
- GPU: Ollama runs llama3.2:3b on the GTX 1080 Ti via CUDA (cuda_v12 runner);
  driver 582.78 (R580 GeForce Security Update, chosen over Studio 581.57: newer,
  security fixes); embeddings stay on CPU (torch +cpu). Kept by the
  pre-registered rule (0 errors/truncated, negatives 2/2, answered+hit >= 10/13,
  median < 7.85 s): 4/4 PASS. Rollback: User variable CUDA_VISIBLE_DEVICES=-1
  + full Ollama restart.
- Lessons: commit after every verified step and update docs at session end (a
  Claude Code session was deleted on 2026-11-27; nothing lost); change one thing
  at a time (driver upgrade deferred); Phase 4's "no network" check missed the
  HF header path; Ollama auto-updates on Windows (0.40.17 -> 0.40.18); an
  environment-variable change needs a full Ollama server restart (reboot is
  simplest); Ollama's prompt cache makes back-to-back benchmark runs
  misleading, compare uncached run against uncached run
- n8n: staging first (scripts/run_api_staging.py), then go-live on the live API
- n8n is started from %USERPROFILE% (its bin loads a .env from the cwd)
- The workflow lives in git (n8n/workflows/); UI edits -> re-export, overwrite
  the JSON, run tests/test_n8n_workflow.py
- Only one published workflow calls the API; schedule every 5 minutes
- Job "succeeded" with failed documents is not an alarm
- Retry On Fail (3 x 5000 ms) for transient HTTP errors; Stop and Error for
  real failures (job not succeeded, poll guard reached)
- Test PDFs kept out of the live inbox (data/test_pdfs/, git-ignored)
- PRE-REGISTERED RULE, Phase 10 Step 3 glossary measurement (recorded before any
  real glossary run): eval store all-minilm-l6-v2_600_120, llama3.2:3b, GPU,
  temperature 0, num_predict 768. 8 pages chosen from the page menu before the run:
  6 definition pages (2 each from LACE, Lecture07, SVM notes) + 2 negative pages (no
  definitions). Each accepted item is labelled by hand: correct (the page defines or
  explains the term AND the definition agrees with the evidence) or wrong. PASS only
  if ALL hold: (1) invalid_output 0/8, truncation included; (2) >= 5/6 definition
  pages have >= 1 correct item; (3) wrong items <= 20% of accepted items on
  definition pages; (4) >= 1/2 negative pages have 0 accepted items; (5) warm median
  (total - load seconds) <= 5 s. Reported, not conditions: identical output on a
  second run, rejection reasons, token counts. FAIL -> no endpoint; diagnose first.
  Page selection (fixed before the run): definition pages LACE p.1, LACE p.2,
  Lecture07 p.4, Lecture07 p.6, SVM notes p.1, SVM notes p.18; negative pages
  LACE p.4 (references), Lecture07 p.1 (title slide).
  Result run 20261128-213349 (dev set): FAIL on condition 2 (4/6); conditions 1, 3
  (20%), 4, 5 passed. These 8 pages are now the DEV set. TEST set (fixed before any
  fix): definition pages LACE p.3, partly_blank_test p.1, Lecture07 p.7, Lecture07
  p.10, SVM notes p.7, SVM notes p.10; negative pages Lecture07 p.9, SVM notes p.26.
  Same 5 conditions, same settings. ONE attempt only: if the test set FAILS, the
  glossary module stays, no endpoint is built, and Phase 10 closes as PARTIAL.
- Glossary on demand per page: nothing stored, no ingestion change
- Grammar schema = shape only (constraint keywords stripped); Pydantic = shape
  only (whole output); all limits checked per item in check_items (one bad item
  never invalidates the page)
- Evidence must be verbatim page text; the definition is in the source's language
- Page-level source remap: evidence found in another single chunk of the same
  page is accepted with that chunk's location (counted in source_remapped); no
  cross-chunk matching
- pydantic>=2.14,<3 declared (already installed via pydantic-settings)
- Dev/test split with the test set locked before any fix; the one-attempt rule
  was applied -> Phase 10 PARTIAL (2026-11-28): structured_output.py,
  glossary.py, get_page_chunks and glossary_smoke.py stay; NO /extract endpoint
- Lessons (Phase 10): valid JSON is not true data; grammar constraints corrupt
  silently; Pydantic validation is all-or-nothing; a dev-set improvement did not
  transfer to new pages; temperature 0 is not deterministic on GPU; mechanical
  checks prove the evidence is real page text, not that it defines the term
- Web UI (Phase 13): plain HTML/CSS/JS (no framework, no npm, no CDN, system
  fonts only). Design since Step B1: monochrome editorial ("luxury hotel")
  instead of Step A's beige + white.
- Palette (Step B1), CSS variables only, no other hues: --ink #111111 (text,
  primary button), --charcoal #2b2b2b (button hover), --graphite #4a4a48
  (muted text), --stone #8a8a86, --mist #d9d9d6 (1px borders), --paper
  #f4f3f0 (page), --white #ffffff (cards). Stone is 3.2:1 on paper (below AA
  4.5:1), so muted TEXT uses graphite (8:1) and stone is used for non-text
  details only (the disabled button background; disabled controls are exempt
  from WCAG contrast). Errors: ink border + filled "!" icon + "ERROR" label,
  no red. Typography: headings in a system serif stack ("Iowan Old Style",
  "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif), large
  and tight; body in the system sans stack; small uppercase letter-spaced
  labels (ASK, ANSWER, SOURCES, ADMIN, ERROR). 2px corners, 1px mist borders,
  no shadow (only the listening pulse), ink rule under the header, outline
  status pill (filled ink for "Backend not configured"); 2px ink focus ring
  with offset on every interactive element; prefers-reduced-motion turns off
  animations and transitions
- Enter rule (Step B1, replaces Step A's "Enter = newline"): Enter sends,
  Shift+Enter inserts a new line; Enter is ignored during IME composition
  (isComposing, or keyCode 229 for Safari; the browser default is kept so the
  composition is confirmed) and while a request runs (no send, no new line).
  Pure helper keyAction; the Ask button still submits; aria-live="polite"
  on the result region
- Voice input (Step B1): Web Speech API, mic button inside the input frame,
  shown only when window.SpeechRecognition or webkitSpeechRecognition
  exists; lang en-US, interimResults true, continuous false; the transcript
  is appended to the text that was in the box (one space) and NEVER
  auto-submits; aria-pressed + "Stop listening" while listening, click again
  stops; a submit stops listening. Error codes map to fixed messages
  (speechErrorMessage): not-allowed / service-not-allowed -> microphone
  permission, no-speech, audio-capture -> no microphone, network -> voice
  service unavailable, aborted -> silent, anything else -> generic. The
  1000-character counter/validation applies after voice input. PRIVACY:
  audio is processed by the browser vendor's speech service (e.g. Google
  for Chrome), not on this PC; the UI says "Voice uses your browser's speech
  service." A local Whisper model is a possible later phase
- Citation markers (Step B1): splitAnswerWithMarkers turns [S<n>] (also
  [s1], [ S1 ], [S1, S3]) into superscript badges (createElement, no
  markup). The badge number is the 1-based position of that source's file +
  page in dedupeCitations(citations), i.e. the numbered Sources list; two S
  numbers on the same file + page share one number; S numbers that are not
  among the citations are dropped (spacing repaired); repeated markers with
  nothing between collapse; spaces before a marker are removed
- Exposure gate (Phase 13 Step C1, api/exposure.py, pure ASGI): a request is
  LOCAL only if its single Host header's hostname (port stripped, any case)
  is exactly 127.0.0.1 or localhost AND none of cf-connecting-ip, cf-ray,
  cf-visitor, cdn-loop, cf-ipcountry, x-forwarded-for, x-forwarded-host,
  forwarded is present; everything else is REMOTE (fail closed).
  request.client.host is never used (uvicorn proxy headers let any local
  caller rewrite it). Public routes for remote requests: POST /query,
  OPTIONS /query (CORS preflight), GET /health; everything else -> 404
  {"detail": "Not Found"} from the gate (app never runs: no body read, no
  job, no admin attempt counted, so remote callers can never trigger the
  admin lockout). Remote GET /health -> {"status": "ok" | "degraded"} only.
  One WARNING per refused request: method + path (repr, max 200 chars),
  never query string, headers or body. Middleware order (outer -> inner):
  ServerError -> TrustedHost -> CORS (only when configured) -> exposure gate
  -> body limit -> ExceptionMiddleware -> routes (as planned; CORS outside
  the gate so 404s and errors carry CORS headers for an allowed origin, and a
  preflight for any path is answered by CORS without reaching the app). Tests
  default TestClient to Host 127.0.0.1 (tests/conftest.py), the way the UI
  and n8n call the API
- CORS (Step C1): RAG_API_CORS_ORIGINS, a list of exact origins, default
  empty = no CORS middleware (same behaviour as before). Each origin must
  match ^https://[a-z0-9.-]+$ (no path, port, "*" or http) else startup
  error. CORSMiddleware: allow_methods POST / GET / OPTIONS, allow_headers
  Content-Type ONLY (X-Admin-Password never allowed cross-origin),
  allow_credentials False, max_age 600
- /query load limits (Step C1, api/query_limits.py, in memory, per process):
  RAG_QUERY_MAX_CONCURRENT (default 2, >= 1) answers in flight for ALL
  callers via a non-blocking semaphore (full -> 429 {"detail": "Server busy,
  try again shortly"}, Retry-After: 5; released in finally, also after
  errors); RAG_PUBLIC_QUERY_PER_MINUTE (default 20, >= 1) for REMOTE callers
  together in a 60 s sliding window with an injectable clock (the
  AttemptLimiter pattern; global because the tunnel gives no trustworthy
  per-client address; 429 with Retry-After = seconds until a slot frees).
  Order: small-talk gate (never counts) -> concurrency -> remote window (a
  busy refusal uses no window slot). 429 bodies never echo the question. The
  UI already maps 429 ("Too many requests. Please wait a moment and try
  again."); no UI change needed
- Hosts (Step C1): the default RAG_API_ALLOWED_HOSTS stays 127.0.0.1,
  localhost. Going public (Step C2/D) means adding "*.trycloudflare.com" in
  .env; that wildcard admits every quick tunnel's host, not only ours, and
  the exposure gate still applies
- CSRF (Step C1): remote POST /ingest/scan is now blocked by the gate (404).
  The LOCAL browser case stays OPEN: a page open in a browser on this PC can
  still POST a text/plain form to http://127.0.0.1:8000/ingest/scan and start
  a scan (n8n's call unchanged); revisit separately
- Step C2 must verify on a REAL tunnel (cloudflared): the Host header
  cloudflared actually forwards (the tunnel hostname, not 127.0.0.1), the
  Cf-* / X-Forwarded-For headers it adds (at least one of the gate's proxy
  headers on every request), that a real tunnel request to /documents, /ui/
  and /ingest/scan gets 404, that /query and /health work, the CORS
  preflight from the real Vercel origin, and Cloudflare's own timeout vs the
  120 s LLM timeout (524 expected for very slow answers). RESULT (Step C2,
  2026-11-30): Host = tunnel host and 6 of the 8 proxy headers present
  (REMOTE twice over); 404s, /query, /health, preflight (placeholder origin)
  and the 3/min limit verified through a real tunnel; the real Vercel origin
  (Step D) and the 524 timeout stay unverified
- Vercel static deploy config (Phase 13 Step D1, in web/, checked against
  the Vercel docs read on 2026-11-30: project-configuration / vercel-json,
  vercel-ignore, configure-a-build): web/vercel.json with $schema
  https://openapi.vercel.sh/vercel.json, "framework": null (preset "Other",
  no build), and one headers rule for source "/(.*)": Content-Security-Policy
  = the index.html meta policy + frame-ancestors 'none' (ignored in a meta
  tag), X-Content-Type-Options nosniff, Referrer-Policy no-referrer,
  Permissions-Policy microphone=(self) (voice input) and camera, geolocation,
  payment, usb, serial, bluetooth, midi, magnetometer, gyroscope,
  accelerometer, display-capture, browsing-topics denied; web/.vercelignore
  excludes tests/. In the Vercel project: Root Directory = web, framework
  preset "Other", build command empty. Unverified in the docs: whether a
  Git-integration deployment honours .vercelignore (the page does not say)
  and that Output Directory "." is relative to the Root Directory (implied)
- scripts/run_tunnel.py (Step D1): pre-checks GET http://127.0.0.1:<port>/
  health (else exit 1) and the same with a *.trycloudflare.com Host + CF-Ray
  (400 Invalid host header -> prints the RAG_API_ALLOWED_HOSTS line to add,
  exit 2), starts cloudflared tunnel --no-autoupdate --url
  http://127.0.0.1:<port> (default port 8000; --cloudflared, default the full
  path, else PATH), prints only the tunnel URL, "Share this link:
  <vercel_url>/?api=<tunnel_url>" (--vercel-url https://<host>, else a hint)
  and cloudflared error lines with addresses masked; cloudflared's output is
  kept in memory only; Ctrl+C / Ctrl+Break stop it (exit 0)
- Public mode (Step D1, docs/PUBLIC_MODE.md): the live API is started as
  today plus uvicorn --no-proxy-headers (privacy: the access log shows
  127.0.0.1, never a forwarded visitor address; the exposure gate never uses
  the client address), .env gets RAG_API_ALLOWED_HOSTS with
  "*.trycloudflare.com" (admits every quick tunnel's host; the gate still
  applies) and RAG_API_CORS_ORIGINS with the real Vercel origin (commented
  lines in .env.example; .env is never edited by the agent), then
  scripts/run_tunnel.py prints the share link. n8n keeps working (it calls
  127.0.0.1 without proxy headers = local). run_api_staging.py serve got
  --no-proxy-headers so staging can run the same way
- cloudflared is NOT on PATH in Claude Code sessions: call it by its full
  path "C:\Program Files (x86)\cloudflared\cloudflared.exe" (version
  2026.11.2). Quick tunnels: `tunnel --no-autoupdate --url
  http://127.0.0.1:8001`; the https://<words>.trycloudflare.com URL appears
  in its log output; stopped with Ctrl+C / CTRL_BREAK (exit 0). Never tunnel
  the live API on 8000 until Step D decides how
- Admin panel (Phase 13 Step B2, web/ only, no backend change): the right
  card shows controls only when resolveApiBase(...) === "" (page on
  127.0.0.1 / localhost), otherwise "Admin works only on the computer
  running the backend." (no security relies on this; the backend checks
  X-Admin-Password). Unlock = GET /documents with the header; the password
  lives ONLY in one module variable (never storage, cookies, URL, console,
  DOM attribute or message; pytest scans web/ for storage APIs, console,
  password-like literals and DOM/URL writes of the password); the input is
  cleared after every attempt; Lock, or any 401 after unlocking ("Admin
  session ended. Unlock again."), clears it and hides the panel. Errors are
  fixed texts by status and context (401 unlock "Wrong password", 429 "Too
  many attempts. Try again in 15 minutes.", 503 "Admin access is not
  configured on the server.", upload 409 / 413 / 422, status 404, network,
  timeout); raw bodies are never shown. Documents: stacked list (name +
  status badge; "N chunks · N attempts · local date time"; error line only
  when present), badges in ink only (done filled, needs_ocr dashed, failed
  2px + "!", processing/pending dotted graphite), friendly empty state,
  Refresh. Upload: one .pdf, FormData field "file", Upload disabled while
  uploading and polling; 202 with job_id -> GET /status every 1.5 s, give up
  after 10 min; the file's outcome comes from summary.files and the chunk
  count from the refreshed /documents (the summary has none); 202 with
  job_id null -> the server note. Timeouts: 30 s per request, 120 s for the
  upload. Pure helpers in web/js/admin.js (statusLabel, adminErrorMessage,
  locksPanel, uploadResultView, isJobFinished, fileOutcomeFromSummary,
  outcomeText, formatTimestamp, documentsView, documentMetaText,
  chunksForFile)
- Small-talk gate (Phase 13, option A: rule-based, NO LLM): POST /query
  first calls smalltalk.classify_smalltalk(question), before any retrieval
  (also before the "no done documents" path). A message that is only small
  talk -> HTTP 200, status "smalltalk", the fixed English reply of its
  category (greeting, how_are_you, thanks, bye, about, ack), citations [],
  sources [], llm_called false, truncated / thinking_leaked false,
  timings.total_seconds measured, the other timings null. Otherwise
  strip_leading_greeting removes an opening greeting phrase that is
  immediately followed by , ! . or - (optional spaces) when a non-empty
  question follows ("hello, what is svm" -> "what is svm"; "hi what is svm"
  and "hi there, what is svm" are NOT stripped); the rest of the pipeline is
  unchanged. Logs hold only the category or "leading greeting stripped".
  Phrase lists, filler words and replies live in src/rag_pipeline/smalltalk.py
  (PHRASES, FILLER_WORDS, REPLIES; pinned by tests/test_smalltalk.py).
  Matching: normalize (NFC, casefold, delete P*/S*/C*/Mn characters incl.
  emoji, collapse whitespace, collapse every run of one letter: "hellooo" ==
  "helo") on both sides; raw text <= 60 characters; tokens read left to
  right, the longest known phrase starting at each position wins, otherwise
  the token must be a filler word; at least one phrase must match; priority
  about > how_are_you > thanks > bye > greeting > ack. A cross-category
  collision would go to the higher-priority category (none exist today).
  The response status type is QueryStatus (AnswerStatus values +
  "smalltalk"); AnswerStatus, check_answer and the evaluator are unchanged.
  Why not an LLM router: (1) grounding would break: a model deciding "this
  is chat" could answer from outside knowledge or skip retrieval for a real
  question, and the Phase 13 language attempts showed llama3.2:3b adds
  outside facts when asked to do more than answer from sources; (2) every
  "hi" would cost a GPU call, and over the planned public tunnel anyone could
  use small talk to burn the GPU; the rule-based gate costs microseconds and
  never reaches retrieval or the LLM
- MIME fix (Step B1): create_app calls mimetypes.add_type("text/javascript",
  ".js" / ".mjs") and add_type("text/css", ".css") before the /ui mount, so
  content types no longer depend on the Windows registry (process-wide,
  idempotent) Left side: query (open to
  everyone, no password; Step A, IMPLEMENTED). Right side: PDF upload (admin
  only) + document list + job progress (Step B, planned; Step A shows a
  placeholder card without controls). The UI is a thin client: it only calls
  the FastAPI endpoints and never touches ChromaDB, SQLite or files directly.
- Phase 13 deployment design (decided 2026-11-29 by the user): the same web/
  folder is (1) served locally by FastAPI at /ui and (2) deployed to Vercel
  as static files only (no Vercel Functions; Step D, planned). The backend
  stays on this PC (127.0.0.1:8000) and is reached from Vercel through a
  Cloudflare quick tunnel (random *.trycloudflare.com host, new on every
  restart; Step C, planned). The PC must be on and the API + tunnel running
  for the Vercel UI to work. Over the tunnel only POST /query (+ GET /health
  if needed) is public; admin routes (/upload, /documents, /status, /ingest*)
  stay localhost-only (refusal for tunnel requests: Step C, planned)
- /ui mount (Step A): StaticFiles(directory=RAG_WEB_DIR, html=True) mounted
  at /ui AFTER every API route (no route shadowed), behind the same
  TrustedHost + body-limit middleware; GET / -> 307 /ui/ (relative Location,
  not in the OpenAPI schema); a missing or non-folder RAG_WEB_DIR stops
  create_app with WebUiDirError (explicit check before anything is built).
  No new dependency (StaticFiles needs only anyio). Middleware order, routes,
  docs-off and TrustedHost unchanged
- All asset paths in web/ are relative (styles.css, app.js, ./js/api.js),
  never starting with "/", so the same files work under /ui/ and at a Vercel
  root
- resolveApiBase rule (web/js/api.js): page host 127.0.0.1 or localhost ->
  "" (same origin); else the ?api= value only if it matches
  ^https://[a-z0-9-]+\.trycloudflare\.com$ (no path, port, trailing slash or
  upper case); else config.js DEFAULT_API_BASE if it matches the same
  pattern; else null -> "Backend not configured", Ask disabled
- textContent rule: every server value (answer, filenames, messages) is
  rendered with textContent / createElement; innerHTML, outerHTML,
  insertAdjacentHTML, document.write, eval, new Function and string
  setTimeout are banned in web/ (pytest scan). Raw response bodies and stack
  traces are never shown: errors map to fixed messages by HTTP status;
  non-JSON bodies (proxy HTML, the 400 "Invalid host header" text) are
  handled without crashing. Client timeout 130 s (AbortController; server
  LLM timeout 120 s). fetch uses credentials "omit"
- Query view: answered -> answer + deduplicated citation list "filename
  — page N" in order; not_found -> the server's fixed message;
  no_citations / bad_citations / empty -> "Could not produce an answer
  grounded in the documents."; timings.total_seconds shown small and muted
- index.html carries a CSP meta tag (default-src 'self'; connect-src 'self'
  https://*.trycloudflare.com; no inline script/style) and referrer
  no-referrer
- JavaScript tests use the built-in Node runner: node --test
  "web/tests/*.test.mjs" (no packages, no package.json; .mjs test files).
  web/tests/ is inside the served folder (harmless; exclude it from Vercel
  in Step D)
- Data fingerprints from Phase 13 on: a PER-FILE list (path | size |
  mtime_ns | SHA-256) before and after, compared line by line, not only an
  aggregate (Phase 13 Step 0 kept only the aggregate)
- PLANNED, Step C (not implemented, not verified): Cloudflare quick tunnel
  (cloudflared not installed; install needs approval), CORS for the Vercel
  origin (CORSMiddleware is installed), tunnel-vs-local detection (options
  from Step 0: Host header, Cf-* headers, a separate listening port;
  request.client.host is spoofable locally via X-Forwarded-For), rate
  limiting / in-flight cap for /query, CSRF fix for POST /ingest/scan
- PLANNED, Step D (not implemented): Vercel static deploy of web/ only
- Admin access IMPLEMENTED (Phase 12 Step C1, 9e532cc): one shared admin
  password; no accounts, no usernames, no login page. Only a scrypt hash is
  stored (RAG_ADMIN_PASSWORD_HASH, "scrypt$16384$8$1$<salt_b64>$<hash_b64>",
  16-byte salt from secrets.token_bytes, 32-byte key, stdlib hashlib; created by
  scripts/make_admin_hash.py); a malformed value stops startup; unset -> admin
  endpoints 503 "Admin access is not configured" (fail closed). The password
  comes in the X-Admin-Password header on every admin request (hiding a button
  is not security); scrypt is recomputed and compared with hmac.compare_digest;
  missing or wrong -> 401 "Invalid admin password" (same body). Lockout: 5
  wrong passwords within 15 min -> 429 for 15 min, checked BEFORE scrypt; a
  correct password does not end an active lockout; a correct password outside
  a lockout clears earlier failures; a MISSING header is not counted (a page
  without the header cannot lock the admin out); in memory, process-wide (not
  per client), reset on restart. The password and header value are never
  logged, returned or put in an exception message (tests + staging logs).
  Settings hide input values in every startup error (hide_input_in_errors) and
  keep the hash out of repr. Never stored in the browser (UI: memory only, re-
  enter after refresh). Valid for localhost only; HTTPS is required before any
  network exposure
- GET /documents (admin only): the documents table from SQLite (doc_id,
  filename, status, attempts, chunk_count, error_message, created_at,
  updated_at), updated_at newest first; no paths, no chunk text
- Upload flow IMPLEMENTED (Phase 12 Step C2, 529a262): POST /upload (admin,
  multipart field "file"; python-multipart approved). require_admin runs before
  the body is read (the route declares no body parameter). Original file name
  through check_filename_format (fixed 422, never echoed) -> <inbox>/<uuid4>.part
  (a scan only sees *.pdf) -> first 5 bytes "%PDF-" else 422 "File is not a
  PDF" -> bytes counted, over RAG_MAX_PDF_BYTES -> 413 -> name already in the
  inbox -> 409 "A file with this name is already in the inbox" (never
  overwritten) -> no-overwrite rename to the final name in the same folder; the
  .part is removed on any failure -> existing single-file ingest job (202 with
  job_id); another job active -> 202, job_id null, note "Saved; it will be
  ingested by the next scan". Duplicate content needs no special code
  (ingestion skips it, placement keeps a copy in processed/). At startup *.part
  files older than 1 hour are deleted from the inbox (WARNING with the count):
  the only deletion in the project, never any other file. UI polls /status;
  n8n keeps scanning data/inbox on its schedule
- python-multipart reduces old-IE full paths ("C:\...", "\\server\...") to the
  base name before the app sees the file name, so such an upload is saved
  under its base name inside the inbox (not 422); a 422 would need an own
  multipart parser
- PRE-REGISTERED RULE, Phase 11 Step 2 answer evaluation (recorded before any real
  answer-eval run): scripts/run_answer_eval.py on a copy of eval store
  all-minilm-l6-v2_600_120, llama3.2:3b, GPU, temperature 0, top_k 5, golden set
  with expected_facts (15 questions). Hand labels by user + mentor BLIND (auto
  outcomes hidden until labels are given): correct = states the expected facts
  with the right direction/negation, adds no false claim, cites an expected page;
  abstained = NOT_FOUND; wrong = any other answered reply; negatives:
  correct_refusal / false_answer. The automatic evaluator is accepted as the
  regression check only if ALL hold: (1) error, invalid and truncated are 0/15;
  (2) auto outcome == hand label on >= 12/13 answerable and 2/2 negatives;
  (3) 0 false-correct (no hand-wrong answer is auto-correct). Reported, not
  conditions: correct/abstained/wrong counts, lexical check counts, latency.
  FAIL -> auto outcome is not used as a gate; hand labels stand; diagnose first.
- correct = right facts (direction/negation) AND an expected page cited; a
  right answer citing a wrong page is wrong (grounding failure, q12)
- Outcomes: correct / abstained / wrong / invalid / needs_label / error;
  negatives correct_refusal / false_answer
- Answer evals run on a fresh copy of the eval store (Chroma rewrites files
  on query)
- Hand labels are blind and committed before the automatic outcomes are
  revealed; the automatic evaluator is accepted as the regression check
  (Phase 11 rule PASS)
- Coverage is reported, not gated (no fail_under)
- Phase8_Concepts_and_Interview_QA.pdf stays out of the eval corpus
  (a new corpus needs a new store and breaks comparison)
- IngestContext now requires chunk_size >= 100 (shared validate_chunk_values)
- NLI citation check not adopted (no cached model, lexical check caught q12)
- Phase 12 rule: API response bodies never contain an absolute path, OS or
  httpx error text, a URL, a traceback or any submitted value; logs (local,
  git-ignored) may keep full detail
- Unhandled exception -> 500 {"detail": "Internal server error"}, traceback
  logged once by the app's handler (uvicorn prints its own copy on its
  console); HTTPException handling unchanged
- One 422 shape everywhere: {"detail": [{"loc", "msg", "type"}]} without
  input/ctx/url; bad /ingest and /upload file names use it too (fixed msg)
- /health ollama.error is a fixed code: unavailable | timeout |
  model_not_found | bad_response; health checks use a 5.0 s timeout
  (HEALTH_CHECK_TIMEOUT_SECONDS, passed as check_ollama(timeout=...)); answer
  chats keep the 120 s client timeout and byte-identical requests
- Job-level error_message (stored, shown by /status) is "<Type> (see logs)";
  per-file summary errors keep their text with paths replaced by file names
- api_host / api_port settings removed (Phase 12 Step A): the bind address
  comes only from uvicorn --host / --port (keep 127.0.0.1); staging no longer
  writes RAG_API_HOST / RAG_API_PORT; an old .env with them is ignored
- Request body limit RAG_API_MAX_BODY_BYTES (default 65536, >= 1024) in a pure
  ASGI middleware: Content-Length over the limit -> 413 before reading; invalid
  Content-Length -> 400; bodies without Content-Length are counted while
  streaming; per-path limits: /upload = RAG_MAX_PDF_BYTES + 65536
- Interactive docs off by default (RAG_API_DOCS_ENABLED=false: /docs, /redoc,
  /openapi.json -> 404)
- TrustedHostMiddleware with RAG_API_ALLOWED_HOSTS (default 127.0.0.1,
  localhost; "*" refused); n8n's Host 127.0.0.1:8000 is allowed (tested on
  staging). Middleware order: ServerErrorMiddleware -> TrustedHost -> body
  limit -> ExceptionMiddleware -> routes (a bad Host is refused whatever the
  body size; no body is read)
- PDF limits RAG_MAX_PDF_BYTES (50 MiB = 52428800, >= 1024) and
  RAG_MAX_PDF_PAGES (500, >= 1), checked in extract_pdf (the only reader of
  the bytes; the page count needs the opened document): stat() size first (file
  not read), then page_count (no page text); PdfTooLargeError /
  PdfTooManyPagesError subclass PdfExtractionError with fixed, path-free
  messages; retry and placement unchanged (moves to failed/ after 3 attempts)
- documents.error_message is stored path-free (replace_paths: full path,
  resolved path and parent folder -> file name); logs keep full detail; rows
  from before Phase 12 Step B1 are not migrated
- Jobs retention RAG_JOB_RETENTION_DAYS (7, >= 1): prune_finished_jobs deletes
  only succeeded/failed jobs that finished before the cutoff, in one
  transaction; queued/running rows and the documents table are never touched;
  no schema change (user_version 2), no new index (expected ~288 scans/day x 7
  days ~ 2016 rows); runs at startup (after recover_interrupted_jobs) and after
  every job; a prune failure is a WARNING only; a just-finished job stays
  readable by GET /status (n8n)
- No Ollama retry in the API: n8n already retries ingestion calls, and /query
  should fail fast with 503
- PRE-REGISTERED RULE, Phase 13 answer language (recorded 2026-11-29 before any
  change or run; ONE attempt). Objective: answers use the language of the
  question (English question -> English answer even when the sources are Roman
  Urdu notes).
  Prompt change: append to SYSTEM_PROMPT as the next numbered rule, verbatim:
  "Write the answer in the same language as the question, even if the sources
  use another language. Keep technical terms, names and numbers exactly as in
  the sources. NOT_FOUND is never translated."
  Roman Urdu flag: a reply is Roman Urdu if it contains >= 3 whole-word,
  case-insensitive hits from: hai, hain, ka, ki, ke, ko, mein, nahi, aur,
  karna, karte, hota, hoti, jata, jati, liye, kya.
  Probes (not in the golden set): P1 "how we use svm", P2 "what is k in knn",
  P3 "how does k-means choose the clusters", P4 "SVM kya hai?" (report only).
  Run: scripts/run_answer_eval.py as in Phase 11/12 (fresh copy of eval store
  all-minilm-l6-v2_600_120, llama3.2:3b, GPU, top_k 5, temperature 0); P1-P4
  through answer_question on a fresh copy of the same store.
  PASS only if ALL hold: (1) error/invalid/truncated 0 on golden 15 + P1-P4;
  (2) negatives 2/2 correct_refusal; (3) correct >= 10/13 and wrong <= 1,
  where every answerable question whose auto outcome differs from the
  baseline 20261129-172816 is decided by a hand label (mentor + user); (4) 0
  Roman Urdu-flagged replies among answered replies to English questions
  (golden answered + P1-P3).
  Reported, not conditions: P4 language, latency, tokens, fact-match and
  lexical-check counts, which answers changed vs baseline, the Roman Urdu flag
  on the BASELINE answers.
  FAIL -> SYSTEM_PROMPT stays unchanged; result recorded; no rewording.
  RESULT (2026-11-29): FAIL on condition 4. Golden run 20261129-192847 +
  probes 20261129-192936 (llama3.2:3b, GPU, top_k 5, temperature 0, git
  d6dc310 dirty = the uncommitted prompt change). (1) error/invalid/truncated
  0/0/0 on 15 + 4: PASS. (2) negatives 2/2 correct_refusal: PASS. (3) the only
  changed answerable outcome was q12 (auto wrong -> correct); hand label by
  mentor + user: q12 = WRONG (the answer does not state that K-Means++ does
  not choose K; the negation is required by the definition of correct) ->
  correct 10, wrong 1: PASS. (4) Roman Urdu-flagged answered replies to
  English questions: q12 (13 hits), P1 (20), P3 (5): FAIL. SYSTEM_PROMPT
  stays unchanged (answering.py and tests/test_answering.py restored).
  Mistake in the pre-registration (mentor's): rule 5 of SYSTEM_PROMPT already
  says "Answer in English in 1 to 3 short sentences"; the new rule was added
  as rule 6 next to it, so for P4 the two rules contradict each other, and
  for English questions the model drifted to Roman Urdu despite both rules.
- PRE-REGISTERED RULE, Phase 13 English post-check + one retry (attempt 2;
  recorded 2026-11-29 before any code change or run; ONE attempt). Objective:
  every answered reply is in English, whatever the language of the question
  or sources. SYSTEM_PROMPT stays byte-identical; only replies flagged as
  Roman Urdu are retried once.
  Mechanism: after check_answer, if status is answered AND roman_urdu_flag
  (answer) is True (>= 3 hits, same 17 words), call the LLM ONCE more with
  the same system prompt, the same sources, and the user message with this
  line appended AFTER the question, verbatim: "Answer in English only. The
  sources may be in Roman Urdu; state their facts in English. Keep technical
  terms, names, numbers and the [S#] citations." Use the retry answer only
  if it is answered (check_answer) AND not flagged; otherwise return the
  first answer unchanged and log a WARNING without question/answer text.
  QueryResponse gets language_retried: bool (true when the retry call was
  made).
  Implementation details fixed before the run: the line is separated from
  the question by one blank line ("\n\n"); for a retried answer the token
  counts and timings are the SUM of both calls, while truncated /
  thinking_leaked / citations come from the call whose answer is returned;
  an LLMError in the retry call keeps the first answer (WARNING), any other
  exception propagates as before.
  Probes fixed now: known P1 "how we use svm", P2 "what is k in knn", P3 "how
  does k-means choose the clusters"; new N1 "how does svm work", N2 "what is
  the role of the kernel in svm", N3 "how is the value of k chosen in knn",
  N4 "what are the steps of k-means", N5 "SVM kya hai?" (English answer
  expected).
  PASS only if ALL hold: (1) golden 15: outcomes identical to baseline
  20261129-172816 on 15/15 and language_retried false on 15/15 (answer texts
  reported; differences without a retry are reported as GPU nondeterminism,
  not hidden); (2) error / invalid / truncated 0 on golden 15 + 8 probes; (3)
  >= 7/8 probe final answers NOT flagged as Roman Urdu; (4) every probe
  answer produced by the retry is hand-checked by mentor + user: 0 retried
  answers state a fact that is not in their cited sources.
  Reported, not conditions: how many probes retried, first vs final answer
  texts, extra latency of retries, citations before/after.
  FAIL -> restore all code, keep results + docs, no rewording.
  RESULT (2026-11-29): FAIL on conditions 2 and 4. Golden run 20261129-200531
  + probes 20261129-200619 (llama3.2:3b, GPU, top_k 5, temperature 0, git
  cc1d376 dirty = the uncommitted retry code). (1) PASS: golden outcomes,
  citations, tokens and answer texts identical to 20261129-172816 on 15/15,
  language_retried false on 15/15. (2) FAIL: N4 "what are the steps of
  k-means" ended no_citations (= invalid); errors and truncated 0. (3) PASS:
  7/8 final probe answers not flagged (N1 still flagged). (4) FAIL: P1 was the
  only answer produced by the retry; hand label by mentor + user: P1 =
  UNFAITHFUL (the retried answer adds a train/test split, gamma and
  accuracy/precision/recall; none of these are in the cited pages 1, 7, 29,
  31). All code and tests restored to cc1d376 (language.py and
  tests/test_english_retry.py deleted); only results + docs committed.
  Main finding: an instruction to restate Roman Urdu facts in English made
  the 3B model add outside knowledge; a faithful Roman Urdu answer is
  preferred over an unfaithful English one. Language attempts are CLOSED for
  llama3.2:3b.
  Rule-design mistake (mentor's): condition 2 measured the unchanged first
  call on new probes (N4 was never retried), not only the effect of the
  retry.
  Observed: N1's retry cited a non-existent S6, check_answer classified it
  bad_citations and the first answer was kept (fail closed worked); short
  Roman Urdu replies can stay under the 3-hit flag (N5 "SVM ek supervised
  machine learning algorithm hai." = 1 hit; N4's opening "K-Means ka
  complete algorithm hai" = 2 hits).

## Open questions
- Questions will be asked in English; document types are lecture slides and
  research papers (decided).
- Roman Urdu notes: RESOLVED (2026-11-23) — keep all-MiniLM-L6-v2 (baseline roman_urdu
  hit@1 0.600, hit@5 1.000, MRR@10 0.750; 5 questions from one document). Revisit if
  Roman Urdu documents grow, users ask in Roman Urdu, or the roman_urdu tag drops in a
  later eval run (Step 3b skipped, see Key decisions)
- Table-aware extraction (q01): keep table rows/columns through cleaning?
  (Phase 13 candidate)
- Automatic citation check (key terms/numbers of the answer present in the
  cited chunk, or an NLI model): Phase 11 candidate
- Structured extraction revisit candidates: extractive definitions (the
  definition must be page text), pattern-based candidates ("X = Y", "X kya
  hai?", "X is a ..."), a larger model on 11 GB VRAM (verify first). Any retry
  needs NEW test pages and a new pre-registered rule
- Per-sentence citation check (map each sentence to its own [S#] chunks
  instead of the union of cited chunks)?
- NLI model for meaning-level citation support (none cached; a download and
  approval would be needed)?
- A larger golden set incl. questions on Phase8_Concepts_and_Interview_QA.pdf
  (needs a new eval store)?
- Language drift with Roman Urdu sources - candidate fixes: instruction after
  the question in the user message, or a post-check with one retry; needs a
  new pre-registered rule and new probes (the Phase 13 prompt rule 6 attempt
  FAILED; with the current prompt the baseline golden answers are 0 flagged,
  but the probes P1-P4 were never run with it). The post-check + one retry
  was tried as attempt 2 and FAILED too; language attempts are CLOSED for
  llama3.2:3b
- A larger model (7-8B on the 11 GB GPU) for language and grounding, as a
  separate phase with its own pre-registered rule?

## Verified versions
Python 3.11.9 | pip 26.3 | setuptools 84.2.1 (upgraded from 65.5.0 by the
sentence-transformers install) | pydantic-settings 2.16.2 |
pydantic 2.14.3 | pytest 9.2.0 | pymupdf 2.1 | numpy 2.4.6 (declared dependency
since Phase 4 Step 2b) | onnxruntime 1.31.1 |
sentence-transformers 6.3.0 | torch 2.15.0+cpu | transformers 5.23.0 |
tokenizers 0.23.3 | huggingface-hub 2.4.0 | chromadb 1.5.9 |
git 2.55.0 | node 24.14.1 | npm 11.11.0 | n8n 2.14.2 | httpx 0.28.1 |
Ollama 0.40.19 (auto-updated from 0.40.18; was 0.40.17) | llama3.2:3b |
granite4.2:3b (rejected) | pydantic 2.14.3 declared (>=2.14,<3, Phase 10) |
fastapi 0.165.0 | starlette 1.10.0 | uvicorn 0.54.0 (declared >=0.54,<1) |
anyio 4.16.0 | httpx2 2.16.2 (via huggingface_hub) | NVIDIA driver 582.78 (was 566.36) |
pytest-cov 7.1.0 | coverage 7.17.5 | python-multipart 0.0.34 (declared
>=0.0.34,<1, Phase 12 Step C2; installed alone, pip check clean)

## Hardware (verified)
Intel Core i5-14400F (10C/16T), 15.8 GB RAM (2 x 8 GB DDR4-3200, dual channel; 5.99-6.82 GB free with
Chrome + VS Code open),
NVIDIA GeForce GTX 1080 Ti 11 GB (Pascal, compute 6.1), installed 2026-11-27,
driver 582.78 (R580, reports CUDA 13.0); LLM on GPU,
Windows 11, PowerShell 5.1

## Risks
- Windows console (cp1252) cannot print some characters (e.g. emoji) from extracted text;
  app.log is UTF-8 and unaffected. Revisit when text is logged to console.
- Test PDFs in data/inbox are git-ignored (local only)
- Line endings: git LF->CRLF warnings on Windows; add .gitattributes in Phase 14.
- Only 15-token margin at 600 (max 241) -> token guard needed in Phase 4 Step 2 (done)
- HF symlink warning on Windows (degraded cache, harmless)
- get_sentence_embedding_dimension renamed to get_embedding_dimension
  (old name gives a FutureWarning)
- With local_files_only=false and no network, a model load can stall ~2 min
- Windows: the Chroma store folder stays locked by the process that opened it (seen on
  data_level0.bin and chroma.sqlite3, even after clear_system_cache) -> no rmtree of
  the store in tests
- DeprecationWarning "legacy embedding function config" whenever
  collection.configuration is read on a collection without an embedding function
- Chroma caches the system per path in-process (SharedSystemClient), so a
  same-process reopen is not a persistence proof (clear the cache or use a fresh
  process)
- Chroma attaches its downloading DefaultEmbeddingFunction unless
  embedding_function=None is passed on EVERY create/get of a collection
- chromadb adds 50 transitive packages (+221 MB, incl. kubernetes, grpcio,
  uvicorn 0.54.0); Phase 8 must still declare uvicorn/fastapi explicitly
- Delete and upsert in replace_document_chunks are not atomic: a crash in between
  leaves a document with no or partial chunks -> SQLite status must stay
  processing/failed until the replace returns, and a re-run fixes it
- vector_store reads the batch limit through the private collection._client; a
  chromadb upgrade may break it (test_batch_size_is_capped_by_client_limit catches it)
- recover_interrupted assumes a single process: running it while another process is
  ingesting would mark that live work failed
- A document stuck in processing is invisible to scans until the next startup
  recovery
- A failed document may keep no or partial chunks in Chroma (upsert failure after
  delete); retrieve() excludes them (done-filter, Phase 6 Step 1), but raw
  query_by_embedding without doc_ids still returns them
- Expected failures are logged once by extraction and once by ingestion (one line,
  no traceback)
- An IngestContext built by hand could pair a model with the wrong name (only
  build_ingest_context guarantees they match)

- safe_move needs the destination on the same volume as the inbox (os.rename); a
  cross-volume folder setting makes every move fail (reported, file stays)
- A file that stays in the inbox after its last allowed attempt can only happen if the
  move keeps failing; it is retried every run (WARNING each time)
- Duplicate copies pile up in processed/ (no dedup of files, by design: never
  delete); since Phase 12 duplicate uploads add to them (staging: the same
  upload twice -> "Lecture07_DecisionTrees (1).pdf")
- safe_move on non-Windows uses hard link + unlink (untested); a crash between them
  leaves the file in both places -> next run moves the inbox copy as 'name (1).pdf'
  (no loss, one extra copy). Test on Linux before Docker (Phase 13).
- A document whose status changes between reading the done ids and the Chroma query
  can still appear in that one retrieve() call (no lock across SQLite and Chroma)
- The $in list grows with every done document; fine at this scale, unmeasured for
  many documents
- build_retrieval_context on an existing but EMPTY Chroma folder: no collection is
  created (RetrievalError), but the Chroma client writes its own chroma.sqlite3 into
  the folder (probe: before [], after ['chroma.sqlite3'])
- retrieval.py imports the ModelLoader type alias from ingestion.py
- roman_urdu tag is confounded with one document: all 5 roman_urdu questions come
  from SVM,K-mean,KNN.pdf, so a per-tag score cannot separate "Roman Urdu text"
  from "this document" (e.g. its formula/diagram extraction)
- Small golden set: 13 answerable questions, so one question moves hit@k by 0.077;
  per-tag groups have 2-5 questions (differences between configs may be noise)
- hit@5 = hit@10 = 1.000 at baseline: the set cannot show improvements at k >= 5,
  only at hit@1/hit@3/MRR
- Negative top-1 similarities (0.218-0.253) sit below the lowest answerable top-1
  (0.363) on this set only; not a validated refusal threshold
- The eval corpus is a snapshot: later inbox changes are not reflected (by design);
  changing it requires a new store (manifest refuses a changed corpus)
- Each eval run retries the invalid and password PDFs until they reach
  max_ingest_attempts (3), then they are skipped (ingestion behaviour, unchanged)
- The baseline result (commit 8bcba2b) was regenerated clean with the old untracked
  result file moved aside; fixed in Step 3a (untracked eval/results/ files ignored)
- measure_chunk_tokens.py loads SentenceTransformer without local_files_only (needs
  HF_HUB_OFFLINE=1 to guarantee no Hub contact) and writes logs/token_report.txt,
  overwritten per run
- llama3.2:3b can cite a retrieved source that does not hold the claim (q12);
  check_answer cannot detect it
- Tables are flattened by cleaning (one value per line), so table questions
  can fail at generation (q01)
- Chroma rewrites its files on a query-only open/close: eval stores are not
  byte-identical across runs (run evals on a copy in Phase 11)
- Uvicorn also binds 127.0.0.1 by default: n8n calling "localhost" is refused
  (Phase 9, not a delay); the workflow uses 127.0.0.1
- A 404 from /api/chat is always reported as "model not found" (a wrong base
  URL also gives 404)
- Cold model load 2-35 s after Ollama unloads the model (keep_alive ~5 min)
- llama3.2:3b license: Llama 3.2 Community License ("Built with Llama" in the
  README, Phase 14)
- Ollama auto-update can change behaviour (0.40.18 started using CUDA)
- NVIDIA R580 is the last driver branch for Pascal (GTX 10); 590+ does not
  support the 1080 Ti
- CUDA 13 dropped pre-Turing GPUs; a future Ollama version may drop the
  CUDA 12 runner and fall back to CPU (check ollama ps after auto-updates;
  CPU path stays documented)
- OLLAMA_VULKAN is true in the server config; CUDA was chosen (check
  server.log library= after updates)
- /health is 500 (fixed body) if Chroma/SQLite fail, e.g. a database lock held
  longer than the 5 s busy timeout (staging, Phase 12 Step A)
- Absolute paths still appear in logs (by design, local and git-ignored);
  documents.error_message rows from before Phase 12 Step B1 are not migrated
  (0 such rows in the live DB at Phase 12 Close)
- CSRF: POST /ingest/scan takes no body, so a page in a browser on this machine
  can start a scan (form text/plain / urlencoded -> 202); accepted for now (it
  only processes the inbox), revisit in Phase 13 with the web UI. /upload is
  protected by the X-Admin-Password header (a form cannot set it)
- On a 500 the uvicorn console also prints its own traceback ("Exception in
  ASGI application"); app.log has exactly one entry from the app's handler
- An over-limit PDF is still hashed twice per attempt (scan + ingest_document,
  streamed) before the size/page check fails it; 3 attempts until failed/
- The admin lockout is global (not per client): anyone who can reach the API
  can lock admin access for 15 min with 5 wrong headers
- The admin lockout counter is in memory and resets on every restart
- HF env vars process-wide, sticky, inherited by child processes
- uvicorn --reload re-runs startup recovery; v2 db unreadable by code <= e4f7ec3
- File replaced between /ingest validation and the job -> new bytes ingested
- "Execute step" on an n8n POST node sends a real request (an extra scan job)
- Imported workflow timezone not applied (set it in the n8n UI after import)
- Empty-inbox scans every 5 min add job rows and log lines (job rows are pruned
  after 7 days since Phase 12 Step B2; log lines are not)
- Staging and live share logs/app.log
- Staging runs accumulate in data/staging/ (never deleted by the script)
- Glossary code exists but is not exposed by the API (Phase 10 PARTIAL)
- check_items returns a 3-tuple (accepted, reasons, remapped count)
- scripts/glossary_smoke.py prints page text, terms and definitions to the
  console (manual script; nothing of it is logged)
- The answer evaluator is validated on one wrong example only
- Facts and labels come from the project authors (not independent)
- fact matching cannot see negation by itself; hand label is the final say
- uvicorn proxy headers are on by default (trusted 127.0.0.1,::1): a local
  caller can set request.client.host through X-Forwarded-For; never base
  tunnel-vs-local or rate limits on it without care (Step C)
- Once tunneled, /query exposes filenames, doc_ids and document content to
  anyone with the URL; Cloudflare's ~100 s origin timeout is shorter than the
  120 s LLM timeout (expect a Cloudflare 524 instead of our 504; inferred)
- Voice input sends audio to the browser vendor's speech service (not local)
- web/tests/ is served under /ui/tests/ (test code only, no secrets)

## Planned roadmap changes
- Phase 12 (DONE 2026-11-29): admin password check, POST /upload (size limit,
  PDF magic-bytes check, file name check, python-multipart 0.0.34), GET
  /documents, plus error-response hardening, request limits, exposure
  controls, PDF limits and jobs retention.
- Phase 13 adds: the premium web UI described in Key decisions (OCR/Docker stay
  optional). Step A (static UI at /ui + query panel, local) DONE 2026-11-29;
  Step B1 (monochrome redesign, Enter to send, voice input, citation
  markers, MIME fix) DONE 2026-11-29; Step B2 admin panel, Step C tunnel +
  CORS + rate limit + CSRF, Step D Vercel static deploy: planned.
- Phase 14 adds: UI screenshots and a short demo in the README.

## Next precise task
User: Step D2 = Vercel signup, import the GitHub repo with Root Directory =
web, framework preset "Other", build command empty; note the
https://<project>.vercel.app origin. Then Step D3 (only when the user starts
it): real origin in .env (RAG_API_CORS_ORIGINS + the *.trycloudflare.com
host), live API in public mode (docs/PUBLIC_MODE.md), run_tunnel.py, end-to-
end check from the Vercel page. Optional: the phone test (Step C2 report).
The answer language rule is closed (FAIL, prompt unchanged); the regression
baseline stays 20261129-172816. The local-browser CSRF on POST /ingest/scan
stays open.
Phase 9 open items stay open.
