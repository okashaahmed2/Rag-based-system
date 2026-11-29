"""Roman Urdu flag for answer texts (Phase 13 pre-registered answer language rule).

A reply is Roman Urdu if it contains >= 3 whole-word, case-insensitive hits
from :data:`ROMAN_URDU_WORDS` (every occurrence counts, repeats included).
Whole word means no letter, digit or underscore directly before or after.

Usage (prints one line per answer of an ``answers.jsonl`` file)::

    .venv\\Scripts\\python.exe scripts\\roman_urdu_flag.py data\\eval\\answer_runs\\<ts>\\answers.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

#: The pre-registered word list (lower case).
ROMAN_URDU_WORDS: tuple[str, ...] = (
    "hai", "hain", "ka", "ki", "ke", "ko", "mein", "nahi", "aur",
    "karna", "karte", "hota", "hoti", "jata", "jati", "liye", "kya",
)
#: Hits needed for the flag.
MIN_HITS = 3

_WORD = re.compile(
    r"(?<!\w)(" + "|".join(ROMAN_URDU_WORDS) + r")(?!\w)", re.IGNORECASE
)


@dataclass(frozen=True)
class FlagResult:
    """Hits found in one text and whether they reach :data:`MIN_HITS`."""

    hits: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.hits)

    @property
    def roman_urdu(self) -> bool:
        return self.count >= MIN_HITS


def roman_urdu_flag(text: str | None) -> FlagResult:
    """Every whole-word list hit in ``text`` (lower-cased, in order); ``None`` -> none."""
    if not text:
        return FlagResult(())
    return FlagResult(tuple(m.group(1).lower() for m in _WORD.finditer(text)))


def flag_answers_file(path: Path) -> list[dict[str, object]]:
    """One row per line of an ``answers.jsonl``: id, outcome, hit count, flag."""
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        result = roman_urdu_flag(record.get("answer"))
        rows.append(
            {
                "id": record.get("id"),
                "outcome": record.get("outcome"),
                "hits": result.count,
                "roman_urdu": result.roman_urdu,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: roman_urdu_flag.py ANSWERS.jsonl\n")
        return 2
    for row in flag_answers_file(Path(args[0])):
        sys.stdout.write(
            f"{row['id']}\t{row['outcome']}\thits={row['hits']}\troman_urdu={row['roman_urdu']}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
