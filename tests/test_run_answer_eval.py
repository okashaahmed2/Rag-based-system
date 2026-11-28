"""Tests for scripts/run_answer_eval.py (tmp project root, stub model, fake Ollama/chat)."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import shutil
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from chromadb.api.shared_system_client import SharedSystemClient

from rag_pipeline.config import PROJECT_ROOT, Settings
from rag_pipeline.extraction import compute_file_doc_id
from rag_pipeline.llm import LLMResponse, LLMTimeoutError, LLMUnavailableError
from rag_pipeline.retrieval import RetrievalContext
from rag_pipeline.vector_store import RetrievedChunk
from tests.test_run_eval import StubModel, body, run_eval, write_pdf

assert run_eval is not None  # registers the ``run_eval`` module the script imports


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "run_answer_eval.py"
    spec = importlib.util.spec_from_file_location("run_answer_eval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("run_answer_eval", module)
    spec.loader.exec_module(module)
    return module


rae = _load_script()

MODEL_NAME = "stub/model"
CONFIG = "model_200_40"
LLM_MODEL = "llama3.2:3b"
NOW = datetime(2026, 11, 29, 10, 0, 0)
STAMP = "20261129-100000"


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


# --- project fixture ------------------------------------------------------------------


def base_for(root: Path, **extra: Any) -> dict[str, Any]:
    return {
        "_env_file": None,
        "project_root": root,
        "embedding_model_name": MODEL_NAME,
        "llm_model": LLM_MODEL,
        **extra,
    }


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project root with a corpus and a built eval store ``model_200_40``."""
    project = tmp_path / "proj"
    corpus = project / run_eval.CORPUS_DIR
    corpus.mkdir(parents=True)
    write_pdf(corpus / "lecture.pdf", [body(1), body(2)])
    write_pdf(corpus / "paper.pdf", [body(3)])
    store = project / run_eval.STORES_DIR / CONFIG
    store.mkdir(parents=True)
    settings = run_eval.eval_settings(store, 200, 40, **base_for(project))
    paths = run_eval.EvalPaths(corpus, store, project / "eval" / "results")
    run_eval.build_eval_store(settings, paths, CONFIG, model_loader=lambda n, local: StubModel())
    SharedSystemClient.clear_system_cache()
    gc.collect()
    return project


def lecture_id(root: Path) -> str:
    return compute_file_doc_id(root / run_eval.CORPUS_DIR / "lecture.pdf")


def golden_file(root: Path, entries: Sequence[dict[str, Any]]) -> Path:
    path = root / "eval" / "golden.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return path


def q(root: Path, qid: str, facts: Any = None, negative: bool = False) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": qid,
        "question": f"SECRET-QUESTION {qid} explains topic",
        "expected": []
        if negative
        else [{"doc_id": lecture_id(root), "filename": "lecture.pdf", "pages": [1]}],
        "tags": ["neg" if negative else "fact"],
    }
    if facts is not None:
        item["expected_facts"] = facts
    return item


def store_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


# --- fakes ----------------------------------------------------------------------------


def response(text: str) -> LLMResponse:
    return LLMResponse(
        text=text, model=LLM_MODEL, done_reason="stop", prompt_tokens=100, completion_tokens=10,
        load_seconds=0.1, prompt_eval_seconds=0.2, eval_seconds=0.3, total_seconds=0.6,
        truncated=False, thinking_leaked=False,
    )


class FakeChat:
    """Replies by question id (taken from the question line of the user message)."""

    def __init__(self, replies: dict[str, str | Exception] | None = None) -> None:
        self.replies = replies or {}
        self.calls: list[str] = []

    def __call__(self, messages: list[dict[str, str]], settings: Settings) -> LLMResponse:
        qid = messages[-1]["content"].rsplit("Question: ", 1)[1].split()[1]
        self.calls.append(qid)
        reply = self.replies.get(qid, "ANSWER-SECRET default [S1].")
        if isinstance(reply, Exception):
            raise reply
        return response(reply)


class FakeOllama:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls = 0

    def __call__(self, settings: Settings) -> dict[str, Any]:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return {"version": "9.9.9-test", "model": settings.llm_model, "model_present": True}


class SpyLoader:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, name: str, local_files_only: bool) -> StubModel:
        self.calls += 1
        return StubModel()


def fixed_retrieve(doc_id: str) -> Any:
    """Two chunks: S1 = page 1 (holds 0.246), S2 = page 2."""

    def retrieve(question: str, context: RetrievalContext, top_k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(f"{doc_id}:0", doc_id, "lecture.pdf", 1, 0, "CHUNK-SECRET gain 0.246", 0.2, 0.8),
            RetrievedChunk(f"{doc_id}:1", doc_id, "lecture.pdf", 2, 1, "CHUNK-SECRET other", 0.4, 0.6),
        ]

    return retrieve


def run(root: Path, golden: Path, **kwargs: Any) -> int:
    kwargs.setdefault("ollama_check", FakeOllama())
    kwargs.setdefault("chat_fn", FakeChat())
    kwargs.setdefault("model_loader", SpyLoader())
    return rae.run_answer_eval(
        golden, kwargs.pop("config", CONFIG), base=kwargs.pop("base", base_for(root)),
        now=lambda: NOW, **kwargs,
    )


def result_path(root: Path) -> Path:
    return root / rae.ANSWER_RESULTS_DIR / f"{STAMP}_{CONFIG}_llama3-2-3b.json"


# --- tests ----------------------------------------------------------------------------


def test_llm_slug() -> None:
    assert rae.llm_slug("llama3.2:3b") == "llama3-2-3b"
    assert rae.llm_slug("Granite4.2:3B") == "granite4-2-3b"


def test_original_store_is_byte_identical_after_a_run(root: Path) -> None:
    original = root / run_eval.STORES_DIR / CONFIG
    before = store_hash(original)
    chat = FakeChat()

    code = run(root, golden_file(root, [q(root, "qa", [["topic"]])]), chat_fn=chat)

    SharedSystemClient.clear_system_cache()
    gc.collect()
    assert code == rae.EXIT_OK
    assert chat.calls == ["qa"]  # the real read path ran on the copy
    assert store_hash(original) == before
    copy = root / rae.RUNS_DIR / STAMP / rae.STORE_SUBDIR
    assert (copy / "manifest.json").read_bytes() == (original / "manifest.json").read_bytes()


def test_existing_destination_is_refused(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / rae.RUNS_DIR / STAMP).mkdir(parents=True)
    chat, loader = FakeChat(), SpyLoader()

    code = run(root, golden_file(root, [q(root, "qa")]), chat_fn=chat, model_loader=loader)

    assert code == rae.EXIT_ERROR
    assert "Run folder already exists" in capsys.readouterr().out
    assert chat.calls == [] and loader.calls == 0
    assert not (root / rae.RUNS_DIR / STAMP / rae.STORE_SUBDIR).exists()
    assert not result_path(root).exists()


def test_missing_store_is_refused(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = run(root, golden_file(root, [q(root, "qa")]), config="model_999_9")

    assert code == rae.EXIT_ERROR
    assert "Eval store not found" in capsys.readouterr().out


def test_manifest_corpus_mismatch_is_refused_before_model_load(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_pdf(root / run_eval.CORPUS_DIR / "new.pdf", [body(5)])
    chat, loader = FakeChat(), SpyLoader()

    code = run(root, golden_file(root, [q(root, "qa")]), chat_fn=chat, model_loader=loader)

    assert code == rae.EXIT_ERROR
    assert "corpus" in capsys.readouterr().out
    assert loader.calls == 0 and chat.calls == []
    assert not result_path(root).exists()


def test_manifest_model_mismatch_is_refused_before_model_load(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = SpyLoader()

    code = run(
        root,
        golden_file(root, [q(root, "qa")]),
        base=base_for(root, embedding_model_name="stub/other"),
        model_loader=loader,
    )

    assert code == rae.EXIT_ERROR
    assert "does not match the configured embedding model" in capsys.readouterr().out
    assert loader.calls == 0


def test_ollama_failure_exits_1_without_chat_or_copy(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chat, loader, ollama = FakeChat(), SpyLoader(), FakeOllama(LLMUnavailableError("down"))

    code = run(
        root, golden_file(root, [q(root, "qa")]), chat_fn=chat, model_loader=loader,
        ollama_check=ollama,
    )

    assert code == rae.EXIT_ERROR
    assert "check_ollama: LLMUnavailableError" in capsys.readouterr().out
    assert ollama.calls == 1 and chat.calls == [] and loader.calls == 0
    assert not (root / rae.RUNS_DIR).exists()


def test_invalid_golden_set_exits_1_before_ollama(root: Path) -> None:
    bad = root / "eval" / "bad.jsonl"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{oops\n", encoding="utf-8")
    ollama = FakeOllama()

    assert run(root, bad, ollama_check=ollama) == rae.EXIT_ERROR
    assert ollama.calls == 0


def full_run(root: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any], str, Path]:
    entries = [
        q(root, "qa", [["0.246"]]),        # correct
        q(root, "qb", [["0.246"]]),        # wrong: cites page 2
        q(root, "qc", [["0.246"]]),        # abstained
        q(root, "qd", [["0.246"]]),        # invalid: no citation
        q(root, "qe"),                     # needs_label
        q(root, "qf", [["0.246"]]),        # error
        q(root, "qn1", negative=True),     # correct_refusal
        q(root, "qn2", negative=True),     # false_answer
    ]
    chat = FakeChat({
        "qa": "ANSWER-SECRET gain 0.246 [S1].",
        "qb": "ANSWER-SECRET gain 0.246 [S2].",
        "qc": "NOT_FOUND",
        "qd": "ANSWER-SECRET no citation",
        "qe": "ANSWER-SECRET something [S1].",
        "qf": LLMTimeoutError("slow"),
        "qn1": "NOT_FOUND",
        "qn2": "ANSWER-SECRET yes 5 [S1].",
    })
    golden = golden_file(root, entries)
    code = run(root, golden, chat_fn=chat, retrieve_fn=fixed_retrieve(lecture_id(root)))
    output = capsys.readouterr().out
    return code, json.loads(result_path(root).read_text(encoding="utf-8")), output, golden


def test_full_run_outcomes_summary_and_files(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, payload, output, golden = full_run(root, capsys)

    assert code == rae.EXIT_ERROR  # one question raised
    by_id = {r["id"]: r for r in payload["questions"]}
    assert {i: r["outcome"] for i, r in by_id.items()} == {
        "qa": "correct", "qb": "wrong", "qc": "abstained", "qd": "invalid",
        "qe": "needs_label", "qf": "error", "qn1": "correct_refusal", "qn2": "false_answer",
    }
    assert by_id["qb"]["reasons"] == ["citation_miss"] and by_id["qb"]["citation_hit"] is False
    assert by_id["qb"]["lexical"] == "unsupported" and by_id["qb"]["missing_tokens"] == ["0.246"]
    assert by_id["qa"]["lexical"] == "supported" and by_id["qa"]["cited"] == [
        {"filename": "lecture.pdf", "page": 1}
    ]
    assert by_id["qe"]["lexical"] == "not_checkable"
    assert by_id["qn2"]["missing_tokens"] == ["5"]
    assert by_id["qf"]["error"] == "LLMTimeoutError" and by_id["qf"]["status"] is None

    summary = payload["summary"]
    assert summary["answerable_outcomes"] == {
        "correct": 1, "wrong": 1, "abstained": 1, "invalid": 1, "needs_label": 1, "error": 1
    }
    assert summary["negative_outcomes"] == {"correct_refusal": 1, "false_answer": 1}
    assert summary["lexical"] == {
        "supported": 1, "unsupported": 2, "not_applicable": 3, "not_checkable": 1
    }
    assert summary["errors"] == 1 and summary["questions"] == 8
    assert "Answerable (6): correct 1, wrong 1, abstained 1, invalid 1, needs_label 1, error 1" in output
    assert "Negative (2): correct_refusal 1, false_answer 1, invalid 0, error 0" in output
    assert "Lexical: supported 1, unsupported 2, not_checkable 1, not_applicable 3" in output
    assert "Errors: 1" in output

    run_info = payload["run"]
    assert run_info["ollama_version"] == "9.9.9-test" and run_info["llm_model"] == LLM_MODEL
    assert run_info["temperature"] == 0.0 and run_info["top_k"] == 5
    assert run_info["num_predict"] == 256
    assert run_info["golden_set"] == {
        "file": "eval/golden.jsonl", "sha256": hashlib.sha256(golden.read_bytes()).hexdigest()
    }
    assert set(run_info["git"]) == {"commit", "dirty"}
    assert run_info["config"] == CONFIG and payload["manifest"]["config"] == CONFIG


def test_tracked_result_has_no_question_answer_or_chunk_text(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full_run(root, capsys)

    text = result_path(root).read_text(encoding="utf-8")
    assert "SECRET-QUESTION" not in text
    assert "ANSWER-SECRET" not in text and "not found in the documents" not in text
    assert "CHUNK-SECRET" not in text


def test_private_answers_file_holds_the_answer_text(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full_run(root, capsys)

    path = root / rae.RUNS_DIR / STAMP / rae.PRIVATE_ANSWERS
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["qa", "qb", "qc", "qd", "qe", "qf", "qn1", "qn2"]
    assert rows[0] == {
        "id": "qa", "outcome": "correct", "answer": "ANSWER-SECRET gain 0.246 [S1].",
        "cited": [{"filename": "lecture.pdf", "page": 1}],
    }
    assert rows[5] == {"id": "qf", "outcome": "error", "answer": None, "cited": []}
    assert "SECRET-QUESTION" not in path.read_text(encoding="utf-8")
    assert "CHUNK-SECRET" not in path.read_text(encoding="utf-8")


def test_existing_result_file_is_not_overwritten(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result_path(root).parent.mkdir(parents=True)
    result_path(root).write_text("keep", encoding="utf-8")

    code = run(root, golden_file(root, [q(root, "qa")]), retrieve_fn=fixed_retrieve(lecture_id(root)))

    assert code == rae.EXIT_ERROR
    assert "cannot write results" in capsys.readouterr().out
    assert result_path(root).read_text(encoding="utf-8") == "keep"


def test_summary_without_successful_questions() -> None:
    records = [{"id": "q", "answerable": True, "outcome": "error", "error": "X", "wall_seconds": 1.0}]

    summary = rae.summarize(records)

    assert summary["wall_seconds_median"] is None and summary["errors"] == 1
    assert "Wall seconds: median n/a, max n/a" in rae.summary_lines(summary)


def test_copy_store_refuses_existing_run_dir(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "f.txt").write_text("x", encoding="utf-8")
    run_dir = tmp_path / "run"

    copied = rae.copy_store(source, run_dir)
    assert (copied / "f.txt").read_text(encoding="utf-8") == "x"
    with pytest.raises(rae.AnswerEvalError, match="already exists"):
        rae.copy_store(source, run_dir)
    shutil.rmtree(run_dir)
