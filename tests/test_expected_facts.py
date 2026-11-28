"""Tests for expected_facts in the golden set and the fact matching helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_pipeline.config import PROJECT_ROOT
from rag_pipeline.evaluation import (
    MAX_FACT_ALTERNATIVES,
    MAX_FACT_CHARS,
    MAX_FACT_GROUPS,
    FactGroupMatch,
    GoldenSetError,
    fact_matches,
    load_golden_set,
    match_fact_groups,
    normalize_match_text,
)

DOC = "a" * 64


def entry(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "q01",
        "question": "What is the gain?",
        "expected": [{"doc_id": DOC, "filename": "x.pdf", "pages": [1]}],
    }
    base.update(overrides)
    return base


def write(tmp_path: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return path


def load_one(tmp_path: Path, **overrides: Any) -> Any:
    return load_golden_set(write(tmp_path, entry(**overrides)))[0]


# --------------------------------------------------------------------------- loading


def test_current_golden_set_has_facts_on_every_answerable_question() -> None:
    questions = load_golden_set(PROJECT_ROOT / "eval" / "golden_set.jsonl")

    assert len(questions) == 15
    assert sum(q.is_answerable for q in questions) == 13
    assert all(bool(q.expected_facts) == q.is_answerable for q in questions)
    assert sum(len(q.expected_facts) for q in questions) == 18


def test_missing_key_means_no_facts(tmp_path: Path) -> None:
    assert load_one(tmp_path).expected_facts == ()


def test_facts_are_parsed_and_stripped(tmp_path: Path) -> None:
    question = load_one(tmp_path, expected_facts=[["0.246"], [" outlook ", "Outlook attribute"]])

    assert question.expected_facts == (("0.246",), ("outlook", "Outlook attribute"))


def test_limits_are_accepted(tmp_path: Path) -> None:
    groups = [
        [f"g{g}a{a}" + "x" * (MAX_FACT_CHARS - 6) for a in range(MAX_FACT_ALTERNATIVES)]
        for g in range(MAX_FACT_GROUPS)
    ]

    assert len(load_one(tmp_path, expected_facts=groups).expected_facts) == MAX_FACT_GROUPS


def test_negative_with_empty_facts_is_allowed(tmp_path: Path) -> None:
    question = load_one(tmp_path, expected=[], expected_facts=[])

    assert question.expected_facts == () and not question.is_answerable


@pytest.mark.parametrize(
    ("facts", "message"),
    [
        ("0.246", "must be a list of groups"),
        ([], "must hold 1..5 groups"),
        ([["a"]] * 6, "must hold 1..5 groups"),
        (["a"], r"expected_facts\[1\] must be a list of 1..5 strings"),
        ([[]], r"expected_facts\[1\] must be a list of 1..5 strings"),
        ([["a", "b", "c", "d", "e", "f"]], r"must be a list of 1..5 strings"),
        ([["ok"], [""]], r"expected_facts\[2\]\[1\] must be a non-empty string"),
        ([["   "]], "must be a non-empty string"),
        ([[3]], "must be a non-empty string"),
        ([["x" * (MAX_FACT_CHARS + 1)]], "longer than 80 characters"),
        ([["Outlook", " outlook  "]], r"expected_facts\[1\]\[2\] repeats an alternative"),
        ([["a  b", "A b"]], "repeats an alternative"),
    ],
)
def test_invalid_facts_raise_with_line_number(tmp_path: Path, facts: Any, message: str) -> None:
    path = write(tmp_path, entry(id="q00"), entry(expected_facts=facts))

    with pytest.raises(GoldenSetError, match=message) as info:
        load_golden_set(path)
    assert info.value.line_number == 2
    assert str(info.value).startswith("line 2: ")


def test_facts_on_a_negative_question_raise(tmp_path: Path) -> None:
    path = write(tmp_path, entry(expected=[], expected_facts=[["x"]]))

    with pytest.raises(GoldenSetError, match="not allowed on a negative question"):
        load_golden_set(path)


def test_same_alternative_in_two_groups_is_allowed(tmp_path: Path) -> None:
    assert load_one(tmp_path, expected_facts=[["tree"], ["tree"]]).expected_facts == (
        ("tree",),
        ("tree",),
    )


# --------------------------------------------------------------------------- normalisation


def test_normalize_collapses_whitespace_and_casefolds() -> None:
    assert normalize_match_text("  Outlook\n\tHAS   0.246  ") == "outlook has 0.246"


def test_normalize_applies_nfc() -> None:
    decomposed = "Café"
    assert normalize_match_text(decomposed) == "café"
    assert fact_matches("café", f"the {decomposed} menu")


def test_normalize_casefold_handles_sharp_s() -> None:
    assert fact_matches("strasse", "Hauptstraße ends") is False
    assert fact_matches("hauptstrasse", "Hauptstraße ends")


# --------------------------------------------------------------------------- fact_matches


@pytest.mark.parametrize(
    ("alternative", "text", "expected"),
    [
        ("0.246", "gain 0.246 for outlook", True),
        ("0.24", "gain 0.246 for outlook", False),
        ("0.246", "gain 10.246", False),
        ("0.246", "the gain is 0.246.", True),
        ("0.246", "the gain (0.246) wins", True),
        ("0.246", "0.246,0.151", True),
        ("tree", "many trees", False),
        ("tree", "a tree.", True),
        ("trees", "decision trees split", True),
        ("Outlook", "OUTLOOK wins", True),
        ("outlook attribute", "Outlook\nattribute wins", True),
        ("K-Means++", "K-Means++ deta hai", True),
        ("K-Means++", "use k-means++.", True),
        ("K-Means", "K-Means++ deta hai", True),
        ("K-Means++", "K-Means deta hai", False),
        ("sabse qareeb", "jo buildings road ke sabse qareeb hain", True),
        ("qareeb", "qareebi", False),
        ("1.9×", "indexing 1.9× faster", True),
        ("38.2", "38.2%", True),
        ("bge-small-en", "the bge-small-en embedding model", True),
        ("bge-small", "the bge-small-en embedding model", True),
        ("x", "", False),
        ("", "anything", False),
        ("   ", "anything", False),
    ],
)
def test_fact_matches(alternative: str, text: str, expected: bool) -> None:
    assert fact_matches(alternative, text) is expected


def test_regex_characters_are_escaped() -> None:
    assert fact_matches("a.b", "a.b") and not fact_matches("a.b", "axb")
    assert fact_matches("(x)", "see (x) here") and not fact_matches("x*", "xxx")


# --------------------------------------------------------------------------- match_fact_groups


def test_match_fact_groups_reports_first_matching_alternative() -> None:
    groups = (("Outlook attribute", "outlook"), ("0.246",), ("humidity",))

    result = match_fact_groups(groups, "Outlook has gain 0.246.")

    assert result == (
        FactGroupMatch(True, "outlook"),
        FactGroupMatch(True, "0.246"),
        FactGroupMatch(False, None),
    )


def test_match_fact_groups_on_empty_text_and_no_groups() -> None:
    assert match_fact_groups((("a",),), "") == (FactGroupMatch(False, None),)
    assert match_fact_groups((), "text") == ()
