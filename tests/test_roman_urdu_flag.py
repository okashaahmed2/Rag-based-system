"""Tests for scripts/roman_urdu_flag.py (pure function + answers.jsonl reader)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from rag_pipeline.config import PROJECT_ROOT


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "roman_urdu_flag.py"
    spec = importlib.util.spec_from_file_location("roman_urdu_flag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("roman_urdu_flag", module)
    spec.loader.exec_module(module)
    return module


flag = _load_script()
MIN_HITS = flag.MIN_HITS
ROMAN_URDU_WORDS = flag.ROMAN_URDU_WORDS
flag_answers_file = flag.flag_answers_file
roman_urdu_flag = flag.roman_urdu_flag


def test_word_list_is_the_pre_registered_one() -> None:
    assert ROMAN_URDU_WORDS == (
        "hai", "hain", "ka", "ki", "ke", "ko", "mein", "nahi", "aur",
        "karna", "karte", "hota", "hoti", "jata", "jati", "liye", "kya",
    )
    assert MIN_HITS == 3


def test_three_hits_flag_two_do_not() -> None:
    assert roman_urdu_flag("SVM ek classifier hai aur margin ko maximize karta").roman_urdu
    assert not roman_urdu_flag("SVM ek classifier hai aur margin maximize karta").roman_urdu


def test_repeats_count() -> None:
    result = roman_urdu_flag("hai hai hai")

    assert result.count == 3
    assert result.roman_urdu


def test_case_insensitive() -> None:
    result = roman_urdu_flag("KYA Hai? Aur")

    assert result.hits == ("kya", "hai", "aur")
    assert result.roman_urdu


@pytest.mark.parametrize(
    "text",
    [
        "Kafka keeps karma kites koalas",  # prefixes only
        "the chai is kind of making hats",  # inside words
        "hai_x ka1 2ke",  # underscore and digits are word characters
    ],
)
def test_whole_words_only(text: str) -> None:
    assert roman_urdu_flag(text).count == 0


def test_punctuation_and_citations_are_boundaries() -> None:
    result = roman_urdu_flag("SVM kya hai? [S1] K ki value, aur.")

    assert result.hits == ("kya", "hai", "ki", "aur")


def test_english_answer_is_not_flagged() -> None:
    text = (
        "A decision tree splits the data on the best feature at each node, and its "
        "leaf nodes give the predicted class. [S1][S3]"
    )
    assert roman_urdu_flag(text).count == 0


@pytest.mark.parametrize("text", [None, "", "NOT_FOUND"])
def test_empty_and_none(text: str | None) -> None:
    assert roman_urdu_flag(text).count == 0


def test_flag_answers_file(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    lines = [
        {"id": "q1", "outcome": "correct", "answer": "K ek number hai jo neighbours ko batata hai"},
        {"id": "q2", "outcome": "correct", "answer": "K is the number of neighbours."},
        {"id": "q3", "outcome": "error", "answer": None},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines) + "\n", encoding="utf-8")

    rows = flag_answers_file(path)

    assert rows == [
        {"id": "q1", "outcome": "correct", "hits": 3, "roman_urdu": True},
        {"id": "q2", "outcome": "correct", "hits": 0, "roman_urdu": False},
        {"id": "q3", "outcome": "error", "hits": 0, "roman_urdu": False},
    ]


def test_main_usage_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert flag.main([]) == 2
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"id": "q9", "outcome": "x", "answer": "kya hai aur"}) + "\n", "utf-8")

    assert flag.main([str(path)]) == 0
    assert capsys.readouterr().out == "q9\tx\thits=3\troman_urdu=True\n"
