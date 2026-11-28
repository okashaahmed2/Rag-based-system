"""Compare automatic answer outcomes with blind hand labels (pre-registered rule).

Usage::

    .venv\\Scripts\\python.exe scripts\\compare_answer_labels.py RESULT.json LABELS.json

``RESULT.json`` is written by ``scripts/run_answer_eval.py``; ``LABELS.json``
holds ``{"run": "<stamp>", "labels": {"<id>": "<label>", ...}, ...}``.

Rule (docs/PROJECT_STATE.md, Phase 11 Step 2), checked mechanically:

1. error, invalid and truncated are 0 over all questions;
2. auto outcome == hand label on >= 12 answerable questions and on every
   negative question (auto ``needs_label`` / ``invalid`` / ``error`` never
   agree, since no hand label takes those values);
3. false-correct (hand ``wrong``, auto ``correct``) is 0.

Reported, not conditions: hand and auto counts per outcome, lexical counts,
median and max wall seconds.

Exit codes: 0 PASS, 1 FAIL, 2 invalid input (unreadable file, different
run ids, missing or extra question ids, a label not allowed for the
question). Writes nothing; prints ASCII only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INPUT = 2

ANSWERABLE_LABELS = ("correct", "abstained", "wrong")
NEGATIVE_LABELS = ("correct_refusal", "false_answer")
#: Condition 2: agreements needed on answerable questions (pre-registered: 12/13).
MIN_ANSWERABLE_AGREEMENT = 12


class InputError(Exception):
    """The result or label file cannot be compared."""


@dataclass(frozen=True)
class Row:
    """One question: automatic outcome next to the hand label."""

    id: str
    answerable: bool
    auto: str
    hand: str
    error: str | None
    truncated: bool
    lexical: str | None
    wall_seconds: float | None

    @property
    def agree(self) -> bool:
        return self.auto == self.hand


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise InputError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InputError(f"{path} does not hold a JSON object")
    return data


def build_rows(result: dict[str, Any], labels_file: dict[str, Any]) -> list[Row]:
    """Pair every result question with its hand label (result order).

    Raises:
        InputError: different run ids, missing/extra ids, or an invalid label.
    """
    try:
        run_id = result["run"]["stamp"]
        questions = result["questions"]
        labels = labels_file["labels"]
        label_run = labels_file["run"]
    except (KeyError, TypeError) as exc:
        raise InputError(f"Missing field in an input file: {exc}") from exc
    if not isinstance(labels, dict) or not isinstance(questions, list):
        raise InputError("'labels' must be an object and 'questions' a list")
    if label_run != run_id:
        raise InputError(f"Run ids differ: result {run_id!r}, labels {label_run!r}")

    ids = [q["id"] for q in questions]
    missing = sorted(set(ids) - set(labels))
    extra = sorted(set(labels) - set(ids))
    if missing or extra:
        raise InputError(
            f"Question ids differ: missing labels {missing or '-'}, extra labels {extra or '-'}"
        )

    rows: list[Row] = []
    for q in questions:
        allowed = ANSWERABLE_LABELS if q["answerable"] else NEGATIVE_LABELS
        hand = labels[q["id"]]
        if hand not in allowed:
            kind = "answerable" if q["answerable"] else "negative"
            raise InputError(
                f"{q['id']}: label {hand!r} not allowed for a {kind} question "
                f"(allowed: {', '.join(allowed)})"
            )
        rows.append(
            Row(
                id=q["id"],
                answerable=bool(q["answerable"]),
                auto=str(q["outcome"]),
                hand=hand,
                error=q.get("error"),
                truncated=bool(q.get("truncated", False)),
                lexical=q.get("lexical"),
                wall_seconds=q.get("wall_seconds"),
            )
        )
    return rows


@dataclass(frozen=True)
class RuleCheck:
    """The three pre-registered conditions."""

    errors: int
    invalid: int
    truncated: int
    answerable_agree: int
    answerable_total: int
    negative_agree: int
    negative_total: int
    false_correct: int

    @property
    def condition1(self) -> bool:
        return self.errors == 0 and self.invalid == 0 and self.truncated == 0

    @property
    def condition2(self) -> bool:
        return (
            self.answerable_agree >= MIN_ANSWERABLE_AGREEMENT
            and self.negative_agree == self.negative_total
        )

    @property
    def condition3(self) -> bool:
        return self.false_correct == 0

    @property
    def passed(self) -> bool:
        return self.condition1 and self.condition2 and self.condition3


def check_rule(rows: Sequence[Row]) -> RuleCheck:
    answerable = [r for r in rows if r.answerable]
    negative = [r for r in rows if not r.answerable]
    return RuleCheck(
        errors=sum(1 for r in rows if r.error is not None or r.auto == "error"),
        invalid=sum(1 for r in rows if r.auto == "invalid"),
        truncated=sum(1 for r in rows if r.truncated),
        answerable_agree=sum(1 for r in answerable if r.agree),
        answerable_total=len(answerable),
        negative_agree=sum(1 for r in negative if r.agree),
        negative_total=len(negative),
        false_correct=sum(1 for r in rows if r.hand == "wrong" and r.auto == "correct"),
    )


def _counts(values: Sequence[str | None]) -> str:
    counter = Counter(str(v) for v in values)
    return ", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "-"


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def report_lines(rows: Sequence[Row], check: RuleCheck) -> list[str]:
    lines = [f"{'id':<6}{'auto':<17}{'hand':<17}agree", "-" * 45]
    lines += [f"{r.id:<6}{r.auto:<17}{r.hand:<17}{'yes' if r.agree else 'no'}" for r in rows]
    lines += [
        "",
        f"CONDITION 1 {_verdict(check.condition1)}: error {check.errors}, invalid "
        f"{check.invalid}, truncated {check.truncated} (all must be 0, n={len(rows)})",
        f"CONDITION 2 {_verdict(check.condition2)}: agreement answerable "
        f"{check.answerable_agree}/{check.answerable_total} (need >= {MIN_ANSWERABLE_AGREEMENT}), "
        f"negatives {check.negative_agree}/{check.negative_total} (need all)",
        f"CONDITION 3 {_verdict(check.condition3)}: false-correct {check.false_correct} "
        "(hand wrong, auto correct; must be 0)",
        f"VERDICT: {_verdict(check.passed)}",
        "",
        "Reported, not conditions:",
        f"  hand counts: {_counts([r.hand for r in rows])}",
        f"  auto counts: {_counts([r.auto for r in rows])}",
        f"  lexical: {_counts([r.lexical for r in rows])}",
    ]
    walls = [r.wall_seconds for r in rows if r.wall_seconds is not None and r.error is None]
    if walls:
        lines.append(f"  wall seconds: median {statistics.median(walls):.2f}, max {max(walls):.2f}")
    else:
        lines.append("  wall seconds: n/a")
    return [line.encode("ascii", "replace").decode("ascii") for line in lines]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare auto answer outcomes with hand labels.")
    parser.add_argument("result", type=Path, help="run_answer_eval result JSON")
    parser.add_argument("labels", type=Path, help="hand label JSON")
    args = parser.parse_args(argv)
    try:
        rows = build_rows(_read_json(args.result), _read_json(args.labels))
    except InputError as exc:
        sys.stdout.write(f"ERROR: {str(exc).encode('ascii', 'replace').decode('ascii')}\n")
        return EXIT_INPUT
    check = check_rule(rows)
    sys.stdout.write("\n".join(report_lines(rows, check)) + "\n")
    return EXIT_PASS if check.passed else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
