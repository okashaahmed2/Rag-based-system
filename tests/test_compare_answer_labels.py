"""Tests for scripts/compare_answer_labels.py (hand-built JSON files in tmp_path)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from rag_pipeline.config import PROJECT_ROOT


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "compare_answer_labels.py"
    spec = importlib.util.spec_from_file_location("compare_answer_labels", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("compare_answer_labels", module)
    spec.loader.exec_module(module)
    return module


cmp = _load_script()

RUN = "20261129-040010"
ANSWERABLE = [f"q{i:02d}" for i in range(1, 14)]
NEGATIVE = ["q14", "q15"]


def question(qid: str, outcome: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": qid,
        "answerable": qid in ANSWERABLE,
        "outcome": outcome,
        "error": None,
        "truncated": False,
        "lexical": "supported" if outcome == "correct" else "not_applicable",
        "wall_seconds": 2.0,
        **extra,
    }


def baseline() -> tuple[dict[str, str], dict[str, str]]:
    """Auto outcomes and hand labels that agree everywhere."""
    auto = {qid: "correct" for qid in ANSWERABLE} | {qid: "correct_refusal" for qid in NEGATIVE}
    auto["q01"] = "abstained"
    auto["q12"] = "wrong"
    return auto, dict(auto)


def write_files(
    tmp_path: Path,
    auto: dict[str, str],
    hand: dict[str, str],
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
    label_run: str = RUN,
) -> tuple[Path, Path]:
    overrides = overrides or {}
    result = {
        "run": {"stamp": RUN},
        "questions": [question(qid, outcome, **overrides.get(qid, {})) for qid, outcome in auto.items()],
    }
    labels = {"run": label_run, "labelled_by": "test", "labels": hand}
    result_path, labels_path = tmp_path / "result.json", tmp_path / "labels.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    return result_path, labels_path


def run(tmp_path: Path, auto: dict[str, str], hand: dict[str, str], **kwargs: Any) -> int:
    return cmp.main([str(p) for p in write_files(tmp_path, auto, hand, **kwargs)])


def snapshot(folder: Path) -> list[tuple[str, int]]:
    return sorted((p.name, p.stat().st_mtime_ns) for p in folder.iterdir())


# --------------------------------------------------------------------------- PASS


def test_full_agreement_passes_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    paths = write_files(tmp_path, auto, hand)
    before = snapshot(tmp_path)

    code = cmp.main([str(p) for p in paths])

    output = capsys.readouterr().out
    assert code == cmp.EXIT_PASS
    assert snapshot(tmp_path) == before
    assert "CONDITION 1 PASS" in output and "CONDITION 2 PASS" in output
    assert "CONDITION 3 PASS" in output and "VERDICT: PASS" in output
    assert "agreement answerable 13/13 (need >= 12), negatives 2/2" in output
    assert "q12   wrong            wrong            yes" in output
    assert "hand counts: abstained 1, correct 11, correct_refusal 2, wrong 1" in output
    assert "auto counts: abstained 1, correct 11, correct_refusal 2, wrong 1" in output
    assert "lexical: not_applicable 4, supported 11" in output
    assert "wall seconds: median 2.00, max 2.00" in output
    assert output.isascii()


def test_one_answerable_disagreement_still_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    auto["q05"] = "abstained"  # hand says correct

    assert run(tmp_path, auto, hand) == cmp.EXIT_PASS
    output = capsys.readouterr().out
    assert "agreement answerable 12/13" in output
    assert "q05   abstained        correct          no" in output


# --------------------------------------------------------------------------- FAIL: one condition each


@pytest.mark.parametrize(
    "override",
    [{"error": "LLMTimeoutError"}, {"truncated": True}],
)
def test_condition1_fails_on_error_or_truncated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], override: dict[str, Any]
) -> None:
    auto, hand = baseline()

    code = run(tmp_path, auto, hand, overrides={"q02": override})

    output = capsys.readouterr().out
    assert code == cmp.EXIT_FAIL
    assert "CONDITION 1 FAIL" in output
    assert "CONDITION 2 PASS" in output and "CONDITION 3 PASS" in output
    assert "VERDICT: FAIL" in output


def test_condition1_fails_on_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An invalid NEGATIVE would also break condition 2 (2/2 needed); an invalid
    # answerable question (12/13 still met) isolates condition 1.
    auto, hand = baseline()
    auto["q03"] = "invalid"

    assert run(tmp_path, auto, hand) == cmp.EXIT_FAIL
    output = capsys.readouterr().out
    assert "CONDITION 1 FAIL: error 0, invalid 1, truncated 0" in output
    assert "CONDITION 2 PASS" in output and "CONDITION 3 PASS" in output


def test_condition2_fails_on_two_answerable_disagreements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    auto["q05"] = "abstained"
    auto["q06"] = "wrong"

    assert run(tmp_path, auto, hand) == cmp.EXIT_FAIL
    output = capsys.readouterr().out
    assert "CONDITION 2 FAIL: agreement answerable 11/13" in output
    assert "CONDITION 1 PASS" in output and "CONDITION 3 PASS" in output


def test_condition2_fails_on_one_negative_disagreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    auto["q14"] = "false_answer"

    assert run(tmp_path, auto, hand) == cmp.EXIT_FAIL
    output = capsys.readouterr().out
    assert "negatives 1/2 (need all)" in output and "CONDITION 2 FAIL" in output
    assert "CONDITION 1 PASS" in output and "CONDITION 3 PASS" in output


def test_needs_label_never_counts_as_agreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    auto["q05"] = "needs_label"
    auto["q06"] = "needs_label"

    assert run(tmp_path, auto, hand) == cmp.EXIT_FAIL
    output = capsys.readouterr().out
    assert "q05   needs_label      correct          no" in output
    assert "agreement answerable 11/13" in output and "CONDITION 2 FAIL" in output
    assert "CONDITION 1 PASS" in output


def test_condition3_fails_on_false_correct(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    auto["q12"] = "correct"  # hand says wrong: one disagreement, so 12/13 still met

    assert run(tmp_path, auto, hand) == cmp.EXIT_FAIL
    output = capsys.readouterr().out
    assert "CONDITION 3 FAIL: false-correct 1" in output
    assert "CONDITION 1 PASS" in output and "CONDITION 2 PASS" in output


def test_false_correct_counts_only_hand_wrong_auto_correct(tmp_path: Path) -> None:
    auto, hand = baseline()
    hand["q05"] = "wrong"       # auto correct -> false-correct
    hand["q06"] = "wrong"       # auto correct -> false-correct
    auto["q07"] = "wrong"       # hand correct -> disagreement, not false-correct
    result, labels = write_files(tmp_path, auto, hand)

    rows = cmp.build_rows(json.loads(result.read_text()), json.loads(labels.read_text()))
    check = cmp.check_rule(rows)

    assert check.false_correct == 2
    assert check.answerable_agree == 10


# --------------------------------------------------------------------------- exit 2


def test_different_run_ids_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    auto, hand = baseline()

    assert run(tmp_path, auto, hand, label_run="other") == cmp.EXIT_INPUT
    assert "Run ids differ" in capsys.readouterr().out


def test_missing_label_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    auto, hand = baseline()
    del hand["q07"]

    assert run(tmp_path, auto, hand) == cmp.EXIT_INPUT
    assert "missing labels ['q07']" in capsys.readouterr().out


def test_extra_label_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    auto, hand = baseline()
    hand["q99"] = "correct"

    assert run(tmp_path, auto, hand) == cmp.EXIT_INPUT
    assert "extra labels ['q99']" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("qid", "label"),
    [
        ("q02", "correct_refusal"),
        ("q02", "needs_label"),
        ("q02", "Correct"),
        ("q14", "correct"),
        ("q14", "abstained"),
        ("q14", "invalid"),
    ],
)
def test_label_not_allowed_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], qid: str, label: str
) -> None:
    auto, hand = baseline()
    hand[qid] = label

    assert run(tmp_path, auto, hand) == cmp.EXIT_INPUT
    assert "not allowed for a" in capsys.readouterr().out


def test_unreadable_or_malformed_files_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    auto, hand = baseline()
    result, labels = write_files(tmp_path, auto, hand)
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    no_labels = tmp_path / "no_labels.json"
    no_labels.write_text(json.dumps({"run": RUN}), encoding="utf-8")

    assert cmp.main([str(broken), str(labels)]) == cmp.EXIT_INPUT
    assert cmp.main([str(result), str(tmp_path / "missing.json")]) == cmp.EXIT_INPUT
    assert cmp.main([str(result), str(no_labels)]) == cmp.EXIT_INPUT
    assert capsys.readouterr().out.count("ERROR:") == 3


def test_committed_label_file_is_valid_shape() -> None:
    path = PROJECT_ROOT / "eval" / "results" / "answers" / "20261129-040010_hand_labels.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["run"] == RUN
    assert set(data["labels"]) == set(ANSWERABLE) | set(NEGATIVE)
    assert all(data["labels"][q] in cmp.ANSWERABLE_LABELS for q in ANSWERABLE)
    assert all(data["labels"][q] in cmp.NEGATIVE_LABELS for q in NEGATIVE)
