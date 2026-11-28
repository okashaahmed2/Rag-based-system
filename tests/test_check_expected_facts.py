"""Tests for scripts/check_expected_facts.py (tiny generated PDFs in tmp_path)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pymupdf
import pytest

from rag_pipeline.config import PROJECT_ROOT
from rag_pipeline.extraction import compute_file_doc_id


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "check_expected_facts.py"
    spec = importlib.util.spec_from_file_location("check_expected_facts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("check_expected_facts", module)
    spec.loader.exec_module(module)
    return module


check = _load_script()


def write_pdf(path: Path, pages: list[str]) -> Path:
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((72, 60), text, fontsize=9)
        pdf.save(path)
    return path


PAGES = [
    "Worked example\nOutlook 0.246\nHumidity 0.151",
    "K-Means++ deta hai smarter initialization.\nCentroids better spread.",
]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "corpus"
    folder.mkdir()
    write_pdf(folder / "notes.pdf", PAGES)
    return folder


def golden_file(tmp_path: Path, corpus: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return path


def question(corpus: Path, qid: str, pages: list[int], facts: Any = None, **extra: Any) -> dict[str, Any]:
    doc_id = compute_file_doc_id(corpus / "notes.pdf")
    item: dict[str, Any] = {
        "id": qid,
        "question": f"SECRET-QUESTION-{qid}",
        "expected": [{"doc_id": doc_id, "filename": "notes.pdf", "pages": pages}],
        **extra,
    }
    if facts is not None:
        item["expected_facts"] = facts
    return item


def snapshot(folder: Path) -> list[tuple[str, int, int]]:
    return sorted(
        (str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in folder.rglob("*")
    )


def test_all_groups_found_exits_0_and_writes_nothing(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = golden_file(
        tmp_path,
        corpus,
        question(corpus, "q01", [1], [["0.246"], ["outlook", "Outlook attribute"]]),
        question(corpus, "q02", [1, 2], [["K-Means++"], ["initialisation", "initialization"]]),
        {"id": "q03", "question": "SECRET-QUESTION-q03", "expected": []},
    )
    before = snapshot(tmp_path)

    code = check.main([str(golden), "--corpus", str(corpus)])

    output = capsys.readouterr().out
    assert code == check.EXIT_OK
    assert snapshot(tmp_path) == before
    assert "'0.246': FOUND p.1" in output
    assert "'Outlook attribute': NOT FOUND" in output
    assert "'K-Means++': FOUND p.2" in output
    assert "'initialisation': NOT FOUND" in output and "'initialization': FOUND p.2" in output
    assert "q03" not in output  # negatives are not checked
    assert "SECRET-QUESTION" not in output
    assert "2 answerable question(s), 2 with expected_facts, 4 group(s), 0 group(s)" in output


def test_missing_group_exits_1(tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    golden = golden_file(
        tmp_path, corpus, question(corpus, "q01", [1], [["0.24"], ["humidity"]])
    )

    code = check.main([str(golden), "--corpus", str(corpus)])

    output = capsys.readouterr().out
    assert code == check.EXIT_MISSING
    assert "group 0: MISSING" in output and "'0.24': NOT FOUND" in output
    assert "group 1: OK" in output
    assert "1 group(s) without a found alternative" in output


def test_fact_on_a_non_expected_page_is_not_found(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = golden_file(tmp_path, corpus, question(corpus, "q01", [2], [["0.246"]]))

    assert check.main([str(golden), "--corpus", str(corpus)]) == check.EXIT_MISSING
    assert "'0.246': NOT FOUND" in capsys.readouterr().out


def test_question_without_facts_is_reported_not_failed(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = golden_file(tmp_path, corpus, question(corpus, "q01", [1]))

    assert check.main([str(golden), "--corpus", str(corpus)]) == check.EXIT_OK
    assert "(no expected_facts)" in capsys.readouterr().out


def test_doc_not_in_corpus_exits_2(tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    item = question(corpus, "q01", [1], [["0.246"]])
    item["expected"][0]["doc_id"] = "b" * 64
    golden = golden_file(tmp_path, corpus, item)

    assert check.main([str(golden), "--corpus", str(corpus)]) == check.EXIT_SETUP
    assert "is not in the corpus" in capsys.readouterr().out


def test_page_beyond_document_exits_2(tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    golden = golden_file(tmp_path, corpus, question(corpus, "q01", [9], [["0.246"]]))

    assert check.main([str(golden), "--corpus", str(corpus)]) == check.EXIT_SETUP
    assert "has no page 9" in capsys.readouterr().out


def test_invalid_golden_and_missing_corpus_exit_2(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert check.main([str(bad), "--corpus", str(corpus)]) == check.EXIT_SETUP

    golden = golden_file(tmp_path, corpus, question(corpus, "q01", [1], [["0.246"]]))
    assert check.main([str(golden), "--corpus", str(tmp_path / "none")]) == check.EXIT_SETUP
    assert "Corpus folder not found" in capsys.readouterr().out


def test_unreadable_pdf_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    doc_id = compute_file_doc_id(folder / "broken.pdf")
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({
            "id": "q01", "question": "q?", "expected_facts": [["x"]],
            "expected": [{"doc_id": doc_id, "filename": "broken.pdf", "pages": [1]}],
        }) + "\n",
        encoding="utf-8",
    )

    assert check.main([str(golden), "--corpus", str(folder)]) == check.EXIT_SETUP
    assert "cannot extract broken.pdf" in capsys.readouterr().out


def test_cleaning_matches_ingestion(tmp_path: Path, corpus: Path) -> None:
    from rag_pipeline.preparation import prepare_document
    from rag_pipeline.config import Settings

    pages = check.cleaned_pages(corpus / "notes.pdf")
    prepared = prepare_document(
        corpus / "notes.pdf", Settings(_env_file=None, chunk_size=600, chunk_overlap=120)
    )

    for chunk in prepared.chunks:
        assert chunk.text in pages[chunk.page_number]
