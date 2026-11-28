"""Answer-level evaluation of the golden set on a COPY of an eval store.

Manual script (real Ollama + embedding model); pytest only runs it with fakes.

Steps, in order (any failure -> exit 1 before the next step):

1. Load the golden set and hash it (SHA-256).
2. ``check_ollama``: Ollama reachable and the model installed; no question
   runs otherwise.
3. Copy ``data/eval/stores/<config>/`` with ``shutil.copytree`` to
   ``data/eval/answer_runs/<YYYYMMDD-HHMMSS>/store/``. The run folder must not
   exist yet. The original store is only read by the copy, never opened.
4. Check the copied ``manifest.json`` with ``run_eval.check_manifest``
   (config name, embedding model, chunk values, corpus doc_ids) BEFORE the
   embedding model is loaded.
5. Every question -> ``answer_question`` on the copy ->
   ``answer_eval.classify_answer`` + ``answer_eval.lexical_check_for``.
6. Write the tracked result file
   ``eval/results/answers/<YYYYMMDD-HHMMSS>_<config>_<llm slug>.json`` (ids,
   statuses, outcomes, reasons, cited file/page, tokens, timings; NO question,
   answer or chunk text) and the private
   ``data/eval/answer_runs/<ts>/answers.jsonl`` (git-ignored: answer text for
   labelling by hand), then print a summary.

Exit codes: 0 all questions ran; 1 setup failure or at least one question
raised an error (the files are still written in the second case).

Usage::

    .venv\\Scripts\\python.exe scripts\\run_answer_eval.py
    .venv\\Scripts\\python.exe scripts\\run_answer_eval.py --golden eval\\golden_set.jsonl --config all-minilm-l6-v2_600_120
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import run_eval

from rag_pipeline.answer_eval import (
    AnswerOutcome,
    LexicalResult,
    classify_answer,
    lexical_check_for,
)
from rag_pipeline.answering import ChatFn, RagAnswer, RetrieveFn, answer_question
from rag_pipeline.config import Settings
from rag_pipeline.embeddings import load_embedding_model
from rag_pipeline.evaluation import GoldenQuestion, GoldenSetError, load_golden_set
from rag_pipeline.ingestion import ModelLoader
from rag_pipeline.llm import LLMError, chat, check_ollama
from rag_pipeline.retrieval import RetrievalError, build_retrieval_context, retrieve

logger = logging.getLogger("run_answer_eval")

#: Locations relative to the project root.
DEFAULT_GOLDEN = Path("eval/golden_set.jsonl")
DEFAULT_CONFIG = "all-minilm-l6-v2_600_120"
RUNS_DIR = Path("data/eval/answer_runs")
ANSWER_RESULTS_DIR = Path("eval/results/answers")
STORE_SUBDIR = "store"
PRIVATE_ANSWERS = "answers.jsonl"
STAMP_FORMAT = "%Y%m%d-%H%M%S"

EXIT_OK = 0
EXIT_ERROR = 1

#: ``check_ollama(settings)`` signature (injected in tests).
OllamaCheck = Callable[[Settings], dict[str, Any]]


class AnswerEvalError(Exception):
    """The run cannot start (store, manifest, Ollama or model problem)."""


def out(line: str = "") -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def llm_slug(model: str) -> str:
    """File-name-safe model name, e.g. ``llama3.2:3b`` -> ``llama3-2-3b``."""
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_store(source: Path, run_dir: Path) -> Path:
    """Copy ``source`` to ``run_dir/store``; refuse an existing ``run_dir``.

    Raises:
        AnswerEvalError: the source is missing or the run folder exists.
    """
    if not source.is_dir():
        raise AnswerEvalError(f"Eval store not found: {source}")
    if run_dir.exists():
        raise AnswerEvalError(f"Run folder already exists (refusing to reuse it): {run_dir}")
    destination = run_dir / STORE_SUBDIR
    shutil.copytree(source, destination)
    return destination


def check_copied_manifest(
    store_dir: Path, config: str, corpus_dir: Path, base: dict[str, Any]
) -> tuple[dict[str, Any], Settings]:
    """Validate the copied store's manifest; return it and settings for the copy.

    The chunk values come from the manifest; the embedding model from the
    configuration. ``run_eval.config_name`` of both must equal ``config``,
    and ``run_eval.check_manifest`` must accept the saved manifest against
    the current corpus. No model is loaded here.

    Raises:
        AnswerEvalError: missing, unreadable or mismatching manifest.
    """
    try:
        saved = run_eval.read_manifest(store_dir / run_eval.MANIFEST_NAME)
    except run_eval.EvalSetupError as exc:
        raise AnswerEvalError(str(exc)) from exc
    if saved is None:
        raise AnswerEvalError(f"No {run_eval.MANIFEST_NAME} in the copied store {store_dir}")
    chunk_size, chunk_overlap = saved.get("chunk_size"), saved.get("chunk_overlap")
    if not isinstance(chunk_size, int) or not isinstance(chunk_overlap, int):
        raise AnswerEvalError("Manifest has no integer chunk_size / chunk_overlap")
    settings = run_eval.eval_settings(store_dir, chunk_size, chunk_overlap, **base)
    expected_config = run_eval.config_name(settings.embedding_model_name, chunk_size, chunk_overlap)
    if expected_config != config:
        raise AnswerEvalError(
            f"Store {config!r} does not match the configured embedding model "
            f"{settings.embedding_model_name!r} (expected store {expected_config!r})"
        )
    expected = run_eval.expected_manifest(settings, config, run_eval.corpus_entries(corpus_dir))
    try:
        run_eval.check_manifest(saved, expected, run_eval.MANIFEST_KEYS)
    except run_eval.EvalSetupError as exc:
        raise AnswerEvalError(str(exc)) from exc
    return saved, settings


# --- per-question records ---------------------------------------------------------


@dataclass(frozen=True)
class QuestionRun:
    """One golden question with its answer (``None`` when it raised)."""

    question: GoldenQuestion
    answer: RagAnswer | None
    wall_seconds: float
    error: str | None


def tracked_record(run: QuestionRun) -> dict[str, Any]:
    """Result-file entry: ids, statuses and numbers only (no text)."""
    q = run.question
    record: dict[str, Any] = {
        "id": q.id,
        "tags": list(q.tags),
        "answerable": q.is_answerable,
        "error": run.error,
    }
    if run.answer is None:
        return {**record, "status": None, "outcome": "error", "reasons": [], "wall_seconds": run.wall_seconds}
    answer = run.answer
    classification = classify_answer(q, answer)
    lexical = lexical_check_for(q, answer)
    return {
        **record,
        "status": answer.status.value,
        "outcome": classification.outcome.value,
        "reasons": list(classification.reasons),
        "citation_hit": classification.citation_hit,
        "missing_fact_groups": list(classification.missing_fact_groups),
        "lexical": lexical.result.value,
        "missing_tokens": list(lexical.missing_tokens),
        "cited": [{"filename": c.filename, "page": c.page_number} for c in answer.citations],
        "invalid_citations": list(answer.invalid_citations),
        "llm_called": answer.llm_called,
        "prompt_tokens": answer.prompt_tokens,
        "completion_tokens": answer.completion_tokens,
        "load_seconds": answer.load_seconds,
        "prompt_eval_seconds": answer.prompt_eval_seconds,
        "eval_seconds": answer.eval_seconds,
        "total_seconds": answer.total_seconds,
        "wall_seconds": run.wall_seconds,
        "truncated": answer.truncated,
        "thinking_leaked": answer.thinking_leaked,
    }


def private_record(run: QuestionRun, outcome: str) -> dict[str, Any]:
    """``answers.jsonl`` entry for labelling by hand (holds the answer text)."""
    answer = run.answer
    return {
        "id": run.question.id,
        "outcome": outcome,
        "answer": None if answer is None else answer.answer_text,
        "cited": []
        if answer is None
        else [{"filename": c.filename, "page": c.page_number} for c in answer.citations],
    }


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Outcome counts (answerable / negative), lexical counts, wall times, errors."""
    walls = [r["wall_seconds"] for r in records if r["error"] is None]
    return {
        "questions": len(records),
        "answerable_outcomes": dict(Counter(r["outcome"] for r in records if r["answerable"])),
        "negative_outcomes": dict(Counter(r["outcome"] for r in records if not r["answerable"])),
        "lexical": dict(Counter(r["lexical"] for r in records if r["error"] is None)),
        "wall_seconds_median": statistics.median(walls) if walls else None,
        "wall_seconds_max": max(walls) if walls else None,
        "errors": sum(1 for r in records if r["error"] is not None),
    }


ANSWERABLE_ORDER = [o.value for o in (
    AnswerOutcome.CORRECT, AnswerOutcome.WRONG, AnswerOutcome.ABSTAINED,
    AnswerOutcome.INVALID, AnswerOutcome.NEEDS_LABEL,
)] + ["error"]
NEGATIVE_ORDER = [o.value for o in (
    AnswerOutcome.CORRECT_REFUSAL, AnswerOutcome.FALSE_ANSWER, AnswerOutcome.INVALID,
)] + ["error"]


def summary_lines(summary: dict[str, Any]) -> list[str]:
    def counts(values: dict[str, int], order: Sequence[str]) -> str:
        return ", ".join(f"{name} {values.get(name, 0)}" for name in order)

    def seconds(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    n_ans = sum(summary["answerable_outcomes"].values())
    n_neg = sum(summary["negative_outcomes"].values())
    return [
        f"Answerable ({n_ans}): {counts(summary['answerable_outcomes'], ANSWERABLE_ORDER)}",
        f"Negative ({n_neg}): {counts(summary['negative_outcomes'], NEGATIVE_ORDER)}",
        "Lexical: " + counts(summary["lexical"], [r.value for r in LexicalResult]),
        f"Wall seconds: median {seconds(summary['wall_seconds_median'])}, "
        f"max {seconds(summary['wall_seconds_max'])}",
        f"Errors: {summary['errors']}",
    ]


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _write_new(path: Path, text: str) -> None:
    """Write ``text`` to a NEW file (``FileExistsError`` if it exists)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


# --- run ----------------------------------------------------------------------------


def run_answer_eval(
    golden_path: Path,
    config: str,
    *,
    base: dict[str, Any] | None = None,
    ollama_check: OllamaCheck = check_ollama,
    chat_fn: ChatFn = chat,
    retrieve_fn: RetrieveFn = retrieve,
    model_loader: ModelLoader = load_embedding_model,
    now: Callable[[], datetime] = datetime.now,
) -> int:
    """Run the whole evaluation (see the module docstring); return the exit code.

    ``base`` holds Settings overrides (tests: ``_env_file``, ``project_root``,
    model names); the injected callables replace Ollama, retrieval and the
    embedding model in tests.
    """
    overrides = dict(base or {})
    settings_base = Settings(**overrides)
    root = settings_base.project_root
    golden = golden_path if golden_path.is_absolute() else root / golden_path
    started_at = now()
    stamp = started_at.strftime(STAMP_FORMAT)
    run_dir = root / RUNS_DIR / stamp

    try:
        questions = load_golden_set(golden)
        golden_sha = sha256_file(golden)
        try:
            info = ollama_check(settings_base)
        except LLMError as exc:
            raise AnswerEvalError(f"check_ollama: {type(exc).__name__}: {exc}") from exc
        store_copy = copy_store(root / run_eval.STORES_DIR / config, run_dir)
        manifest, settings = check_copied_manifest(
            store_copy, config, root / run_eval.CORPUS_DIR, overrides
        )
        try:
            context = build_retrieval_context(settings, model_loader=model_loader)
        except RetrievalError as exc:
            raise AnswerEvalError(f"retrieval setup: {exc}") from exc
    except (AnswerEvalError, GoldenSetError, OSError) as exc:
        out(f"ERROR: {exc}")
        return EXIT_ERROR

    out(
        f"Run {stamp}: config {config}, model {settings.llm_model}, Ollama {info.get('version')}, "
        f"top_k {settings.query_top_k}, {len(questions)} question(s)"
    )
    runs: list[QuestionRun] = []
    for question in questions:
        started = time.perf_counter()
        try:
            answer = answer_question(
                question.question, context, settings, retrieve_fn=retrieve_fn, chat_fn=chat_fn
            )
            error = None
        except (LLMError, RetrievalError, ValueError) as exc:
            answer, error = None, type(exc).__name__
            logger.warning("Question %s failed: %s", question.id, error)
        runs.append(QuestionRun(question, answer, time.perf_counter() - started, error))

    records = [tracked_record(r) for r in runs]
    summary = summarize(records)
    payload = {
        "run": {
            "started_at": started_at.astimezone().isoformat(timespec="seconds"),
            "stamp": stamp,
            "git": run_eval.git_state(root),
            "config": config,
            "store_copy": _relative(store_copy, root),
            "ollama_version": info.get("version"),
            "llm_model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "top_k": settings.query_top_k,
            "num_predict": settings.llm_max_answer_tokens,
            "num_ctx": settings.llm_num_ctx,
            "golden_set": {"file": _relative(golden, root), "sha256": golden_sha},
        },
        "manifest": manifest,
        "summary": summary,
        "questions": records,
    }
    result_path = root / ANSWER_RESULTS_DIR / f"{stamp}_{config}_{llm_slug(settings.llm_model)}.json"
    private_path = run_dir / PRIVATE_ANSWERS
    try:
        _write_new(result_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        _write_new(
            private_path,
            "".join(
                json.dumps(private_record(r, rec["outcome"]), ensure_ascii=False) + "\n"
                for r, rec in zip(runs, records)
            ),
        )
    except OSError as exc:
        out(f"ERROR: cannot write results: {exc}")
        return EXIT_ERROR

    lines = summary_lines(summary)
    lines += [f"Result file: {result_path}", f"Private answers: {private_path}"]
    for line in lines:
        out(line.encode("ascii", "replace").decode("ascii"))
    return EXIT_ERROR if summary["errors"] else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Answer-level evaluation on a copy of an eval store.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help=f"default: {DEFAULT_GOLDEN}")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"default: {DEFAULT_CONFIG}")
    args = parser.parse_args(argv)
    return run_answer_eval(args.golden, args.config)


if __name__ == "__main__":
    sys.exit(main())
