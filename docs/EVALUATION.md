# Evaluation report

Final evaluation of the RAG pipeline (Phase 11). Every number comes from a
committed result file under `eval/results/` or from `docs/PROJECT_STATE.md`.

| Source | Content |
|---|---|
| `eval/results/2026-11-23_all-minilm-l6-v2_{600_120,400_80,800_120}.json` | retrieval runs |
| `eval/results/answers/20261129-040010_all-minilm-l6-v2_600_120_llama3-2-3b.json` | answer run 1 |
| `eval/results/answers/20261129-040010_hand_labels.json` | blind hand labels for run 1 |
| `eval/results/answers/20261129-154721_all-minilm-l6-v2_600_120_llama3-2-3b.json` | answer run 2 (re-run) |

## 1. Setup

**Corpus** (`data/eval/corpus/`, a one-time copy of the inbox; 8 files, 7
distinct `doc_id`s). Ingest outcome of the 600/120 store:

| File | Status | Chunks |
|---|---|---|
| LACE_research_paper_2col.pdf | done | 24 |
| Lecture07_DecisionTrees.pdf | done | 17 |
| SVM,K-mean,KNN.pdf | done | 43 |
| partly_blank_test.pdf | done | 2 |
| svm_copy_renamed.pdf | duplicate of SVM,K-mean,KNN.pdf (same `doc_id`) | 43 |
| scanned_notes_test.pdf | needs_ocr | 0 |
| not_a_pdf_test.pdf | failed | - |
| password_protected_test.pdf | failed | - |

**Golden set** (`eval/golden_set.jsonl`): 15 questions, 13 answerable, 2
negative. Tags: fact 5, roman_urdu 5, comparison 4, table 2, definition 2,
negative 2 (a question can carry two tags). Relevance is labelled per
`(doc_id, page)`. Every answerable question carries `expected_facts` (18 groups
in total); `scripts/check_expected_facts.py` confirms that every group occurs
on an expected page.

**Configuration**

| Setting | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (dim 384, CPU) |
| Chunking | 600 characters, overlap 120 |
| Retrieval | top_k 5, done documents only |
| LLM | llama3.2:3b via Ollama 0.40.19, temperature 0, num_ctx 4096, num_predict 256 |
| Hardware | NVIDIA GTX 1080 Ti 11 GB; `ollama ps`: 100% GPU |

## 2. Retrieval metrics

13 answerable questions (negatives are excluded from the metrics).

| Config | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|
| **600/120 (baseline)** | 0.692 | 0.846 | 1.000 | 1.000 | 0.795 |
| 400/80 | 0.615 | 0.846 | 1.000 | 1.000 | 0.753 |
| 800/120 | 0.615 | 0.769 | 1.000 | 1.000 | 0.746 |

First relevant rank at 600/120: q01 3, q06 4, q10 4, q12 2; all others 1.
Top-1 similarity: answerable min 0.363 / median 0.651 / max 0.809; negatives
q14 0.253, q15 0.218.

**Decision rule** (pre-registered 2026-11-23): replace 600/120 only if hit@5
stays 1.000, MRR@10 improves by >= 0.05 and no answerable question leaves the
top 5. 400/80 FAIL (MRR -0.042), 800/120 FAIL (MRR -0.049). 600/120 stays.

## 3. Answer metrics

Run 20261129-040010 (commit 0a221f9, clean tree), hand labels vs automatic
outcomes:

| Outcome | Hand | Auto |
|---|---|---|
| correct | 10 | 10 |
| abstained (NOT_FOUND) | 2 (q01, q03) | 2 |
| wrong | 1 (q12) | 1 |
| correct_refusal (negatives) | 2/2 | 2/2 |
| false_answer | 0 | 0 |

- Agreement: 15/15 questions (13/13 answerable, 2/2 negative).
- Errors 0, invalid 0, truncated 0.
- Lexical citation check: supported 10, unsupported 1 (q12), not_applicable 4.
- Wall time per question: median 0.98 s, max 27.57 s. The max is q01, the first
  question, of which 24.71 s is model load; the second-highest value is 1.34 s.

**Re-run** 20261129-154721 (commit 9564dd8, clean tree; same golden set
SHA-256):

- Status, automatic outcome, cited (file, page) and lexical result are
  identical on 15/15 questions; the answer texts are identical too (15/15).
- Wall time: median 1.12 s, max 31.02 s (q01, 28.07 s model load).

## 4. Evaluator validation

Rule pre-registered in `docs/PROJECT_STATE.md` (commit 0a221f9) before the
first answer run. Hand labels were given blind by user and mentor and
committed in bb5068b before the automatic outcomes were shown. Checked by
`scripts/compare_answer_labels.py`:

| Condition | Result |
|---|---|
| (1) error, invalid, truncated 0/15 | PASS (0, 0, 0) |
| (2) auto == hand on >= 12/13 answerable and 2/2 negatives | PASS (13/13, 2/2) |
| (3) 0 false-correct (hand wrong, auto correct) | PASS (0) |

Verdict: **PASS**. The automatic outcome is accepted as the regression check.

## 5. Known misses

| Question | Outcome | Cause |
|---|---|---|
| q01 (table) | abstained | Tables are flattened by cleaning (one value per line), so table questions can fail at generation (PROJECT_STATE, Risks). The expected page was at retrieval rank 3 (inside top_k 5). |
| q03 (fact) | abstained | The model replied NOT_FOUND although the expected page was at retrieval rank 1. Whether the specific "Pipeline" paragraph chunk was among the retrieved chunks is not verified (page-level check only). |
| q12 (fact) | wrong | The facts are right (K-Means++ does not choose K; it improves initial centroid selection), but the answer cites only SVM notes p.20 (WCSS); K-Means++ is on pp.21-22. Auto reason `citation_miss`; lexical `unsupported` (missing "initial centroid"). |

## 5a. Answer language attempt (Phase 13, FAIL)

Goal: an English question gets an English answer even when the sources are
the Roman Urdu notes. One pre-registered attempt (rule in
`docs/PROJECT_STATE.md`, commit d6dc310, before any change or run): append to
`SYSTEM_PROMPT` as rule 6 "Write the answer in the same language as the
question, even if the sources use another language. Keep technical terms,
names and numbers exactly as in the sources. NOT_FOUND is never translated."
A reply counts as Roman Urdu with >= 3 whole-word hits from a fixed 17-word
list (`scripts/roman_urdu_flag.py`).

| Run | File |
|---|---|
| golden, with rule 6 | `eval/results/answers/20261129-192847_all-minilm-l6-v2_600_120_llama3-2-3b.json` |
| probes P1-P4, with rule 6 | `eval/results/answers/20261129-192936_probes_all-minilm-l6-v2_600_120_llama3-2-3b.json` |
| baseline (unchanged prompt) | `eval/results/answers/20261129-172816_all-minilm-l6-v2_600_120_llama3-2-3b.json` |

| Condition | Result |
|---|---|
| (1) error / invalid / truncated 0 on golden 15 + P1-P4 | PASS (0 / 0 / 0) |
| (2) negatives 2/2 correct_refusal | PASS |
| (3) correct >= 10/13, wrong <= 1 (changed outcomes by hand label) | PASS: only q12 changed (auto wrong -> correct); hand label by mentor + user WRONG (it does not state that K-Means++ does not choose K) -> correct 10, wrong 1 |
| (4) 0 Roman Urdu answered replies to English questions | **FAIL**: q12 (13 hits), P1 "how we use svm" (20), P3 "how does k-means choose the clusters" (5) |

Verdict: **FAIL** on condition 4. `SYSTEM_PROMPT` is unchanged and the
regression baseline stays 20261129-172816.

Reported, not conditions: P2 "what is k in knn" answered in English; P4 "SVM
kya hai?" answered in Roman Urdu; on the baseline golden run the flag finds
0 Roman Urdu answers; answer texts changed on 7 of 13 answerable questions
(q02, q04, q07, q09, q11, q12, q13); median wall 1.15 s, max 3.03 s.

Mistake in the pre-registration: rule 5 already said "Answer in English in 1
to 3 short sentences". The new rule stood next to it, contradicting it for a
Roman Urdu question, and the English questions still drifted into Roman Urdu.
Open: an instruction after the question in the user message, or a post-check
with one retry; either needs a new pre-registered rule and new probes.

## 5b. English post-check + one retry (Phase 13, attempt 2, FAIL)

Goal: every answered reply in English, `SYSTEM_PROMPT` byte-identical. Rule
pre-registered in `docs/PROJECT_STATE.md` (commit cc1d376) before any code or
run: after `check_answer`, an answered reply with >= 3 Roman Urdu hits gets
ONE more LLM call with the same system prompt and sources and, after the
question, the line "Answer in English only. The sources may be in Roman Urdu;
state their facts in English. Keep technical terms, names, numbers and the
[S#] citations." The retry answer is used only if it is answered and not
flagged; otherwise the first answer is kept.

| Run | File |
|---|---|
| golden, with the post-check | `eval/results/answers/20261129-200531_all-minilm-l6-v2_600_120_llama3-2-3b.json` |
| 8 probes, with the post-check | `eval/results/answers/20261129-200619_probes_all-minilm-l6-v2_600_120_llama3-2-3b.json` |
| baseline (no post-check) | `eval/results/answers/20261129-172816_all-minilm-l6-v2_600_120_llama3-2-3b.json` |

| Condition | Result |
|---|---|
| (1) golden outcomes identical to the baseline on 15/15, no retry | PASS (outcomes, cited pages, tokens and answer texts identical; language_retried false on 15/15) |
| (2) error / invalid / truncated 0 on golden 15 + 8 probes | **FAIL**: N4 "what are the steps of k-means" answered without a citation (no_citations = invalid); N4 was never retried |
| (3) >= 7/8 probe final answers not flagged | PASS (7/8; N1 still flagged) |
| (4) 0 retried answers with a fact outside their cited sources (hand check, mentor + user) | **FAIL**: P1 (the only retry answer used) is UNFAITHFUL; it adds a train/test split, gamma and accuracy/precision/recall, none of which are in the cited pages 1, 7, 29, 31 |

Verdict: **FAIL** on conditions 2 and 4. All code was restored; the
regression baseline stays 20261129-172816.

| Probe | Retried | First (hits) | Final (hits) |
|---|---|---|---|
| P1 how we use svm | yes, used | answered (16) | answered (0), unfaithful |
| P2 what is k in knn | no | answered (0) | same |
| P3 how does k-means choose the clusters | no | answered (0) | same |
| N1 how does svm work | yes, not used (retry cited S6 of 5 sources) | answered (9) | same as first |
| N2 what is the role of the kernel in svm | no | answered (0) | same |
| N3 how is the value of k chosen in knn | no | answered (0) | same |
| N4 what are the steps of k-means | no | no_citations (2) | same |
| N5 SVM kya hai? | no | answered (1), Roman Urdu | same |

**Main finding:** asking the 3B model to restate Roman Urdu facts in English
made it add outside knowledge. A faithful Roman Urdu answer is preferred over
an unfaithful English one. Language attempts are closed for llama3.2:3b.

**Mistake in the rule design (mentor's):** condition 2 also measured the
unchanged first call on new probes (N4 was never retried), not only the
effect of the retry.

**Also observed:** the fail-closed path worked (N1's retry cited a
non-existent S6, `check_answer` classified it bad_citations and the first
answer was kept). Short Roman Urdu replies can stay under the 3-hit flag (N5:
1 hit). The one used retry took 2.90 s in total against about 0.5-1.3 s for a
probe without retry.

**Open:** a larger model (7-8B on the 11 GB GPU) for language and grounding,
as a separate phase with its own pre-registered rule.

## 6. Limitations

- Small set: 13 answerable questions, so one question moves a rate by 0.077;
  per-tag groups hold 2-5 questions.
- Only one wrong answer in the run, so the false-correct condition was tested
  on a single example.
- The expected facts were written by the project authors, not by independent
  annotators.
- The lexical check uses the union of all cited chunks, not the chunk cited by
  each sentence; claims without a number or a labelled fact are not checked.
- The roman_urdu tag is confounded with one document (all 5 questions come
  from SVM,K-mean,KNN.pdf).
- `Phase8_Concepts_and_Interview_QA.pdf` (in the live store) is not part of
  the eval corpus.
- The glossary extraction (Phase 10, PARTIAL) is not exposed by the API and is
  not part of this evaluation.

## 7. How to reproduce

From the project root, with Ollama running and `llama3.2:3b` installed:

```powershell
# Expected facts occur on the expected pages (exit 0)
.venv\Scripts\python.exe scripts\check_expected_facts.py eval\golden_set.jsonl

# Retrieval metrics (builds or reuses data/eval/stores/<config>/)
.venv\Scripts\python.exe scripts\run_eval.py
.venv\Scripts\python.exe scripts\run_eval.py --chunk-size 400 --chunk-overlap 80
.venv\Scripts\python.exe scripts\run_eval.py --chunk-size 800 --chunk-overlap 120
.venv\Scripts\python.exe scripts\compare_eval.py eval\results\2026-11-23_all-minilm-l6-v2_600_120.json eval\results\2026-11-23_all-minilm-l6-v2_400_80.json eval\results\2026-11-23_all-minilm-l6-v2_800_120.json

# Answer evaluation on a copy of the 600/120 store (writes eval\results\answers\<ts>_...json)
ollama ps
.venv\Scripts\python.exe scripts\run_answer_eval.py

# Automatic outcomes vs hand labels
.venv\Scripts\python.exe scripts\compare_answer_labels.py eval\results\answers\20261129-040010_all-minilm-l6-v2_600_120_llama3-2-3b.json eval\results\answers\20261129-040010_hand_labels.json

# Tests with coverage
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --cov --cov-report=term-missing
```

`run_eval.py` writes one result file per config and day
(`eval/results/<date>_<config>.json`, overwritten on a same-day re-run).
`run_answer_eval.py` refuses an existing run folder and never overwrites a
result file.
