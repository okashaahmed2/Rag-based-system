"""Answer-level evaluation of RAG answers (pure: no model, no store, no LLM).

Two independent checks per golden question:

* :func:`classify_answer` -> :class:`AnswerOutcome` with reasons.

  Answerable question:

  - ``not_found`` -> ``abstained``
  - ``no_citations`` / ``bad_citations`` / ``empty`` -> ``invalid``
  - ``answered`` without ``expected_facts`` -> ``needs_label`` (a human decides)
  - ``answered`` -> ``correct`` only if a cited ``(doc_id, page)`` is an
    expected page (citation hit) AND every fact group matches the answer
    text with its ``[S#]`` markers removed; otherwise ``wrong`` with the
    reasons ``citation_miss`` and/or ``missing_fact_groups=[i, ...]``
    (0-based group indices).

  Negative question: ``not_found`` -> ``correct_refusal``; ``answered`` ->
  ``false_answer``; any other status -> ``invalid``.

* :func:`lexical_citation_check` -> :class:`LexicalResult`: are the
  checkable items of the answer (every number, every matched fact
  alternative) present in the text of the cited chunks?

Nothing here logs; results hold ids, statuses, reasons and short tokens,
never question or chunk text.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_pipeline.answering import AnswerStatus, RagAnswer
from rag_pipeline.evaluation import (
    FactGroupMatch,
    FactGroups,
    GoldenQuestion,
    fact_matches,
    match_fact_groups,
    normalize_match_text,
)

#: Same citation-group syntax as ``answering`` (``[S1]``, ``[S1, S3]``); a test
#: keeps the two patterns identical.
CITATION_MARKER = re.compile(r"\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]", re.IGNORECASE)
#: An integer or decimal number that is not part of a word or another number.
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")

REASON_CITATION_MISS = "citation_miss"
REASON_MISSING_FACT_GROUPS = "missing_fact_groups"
REASON_NO_EXPECTED_FACTS = "no_expected_facts"
REASON_NOT_FOUND = "not_found"
REASON_ANSWERED_NEGATIVE = "answered_negative"


class AnswerOutcome(enum.Enum):
    """Answer-level outcome of one golden question."""

    CORRECT = "correct"
    ABSTAINED = "abstained"
    WRONG = "wrong"
    INVALID = "invalid"
    NEEDS_LABEL = "needs_label"
    CORRECT_REFUSAL = "correct_refusal"
    FALSE_ANSWER = "false_answer"


class LexicalResult(enum.Enum):
    """Result of :func:`lexical_citation_check`."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    NOT_CHECKABLE = "not_checkable"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class AnswerClassification:
    """Result of :func:`classify_answer`.

    Attributes:
        outcome: The outcome.
        reasons: Short machine-readable reasons (empty for ``correct`` /
            ``correct_refusal``).
        citation_hit: Some cited ``(doc_id, page)`` is an expected page;
            ``None`` for a negative question.
        fact_matches: Per fact group, matched against the answer text
            (empty when not checked).
        missing_fact_groups: 0-based indices of unmatched groups.
    """

    outcome: AnswerOutcome
    reasons: tuple[str, ...]
    citation_hit: bool | None
    fact_matches: tuple[FactGroupMatch, ...] = ()
    missing_fact_groups: tuple[int, ...] = ()


@dataclass(frozen=True)
class LexicalCheck:
    """Result of :func:`lexical_citation_check`.

    Attributes:
        result: The verdict.
        checked_tokens: Items that were looked up in the cited text.
        missing_tokens: Items not found there (non-empty only for ``unsupported``).
    """

    result: LexicalResult
    checked_tokens: tuple[str, ...] = ()
    missing_tokens: tuple[str, ...] = ()


def strip_citation_markers(text: str) -> str:
    """``text`` with every ``[S#]`` citation group replaced by a space."""
    return CITATION_MARKER.sub(" ", text)


def find_numbers(text: str) -> tuple[str, ...]:
    """Integers and decimals in ``text`` (``[S#]`` markers ignored), unique, in order."""
    seen: dict[str, None] = {}
    for number in NUMBER.findall(strip_citation_markers(text)):
        seen.setdefault(number, None)
    return tuple(seen)


def citation_hit(question: GoldenQuestion, answer: RagAnswer) -> bool | None:
    """Some cited ``(doc_id, page)`` is an expected page; ``None`` for a negative."""
    if not question.is_answerable:
        return None
    expected = {(s.doc_id, page) for s in question.expected for page in s.pages}
    return any((c.doc_id, c.page_number) in expected for c in answer.citations)


def classify_answer(question: GoldenQuestion, answer: RagAnswer) -> AnswerClassification:
    """Outcome of ``answer`` for ``question`` (rules in the module docstring)."""
    status = answer.status
    if not question.is_answerable:
        if status is AnswerStatus.NOT_FOUND:
            return AnswerClassification(AnswerOutcome.CORRECT_REFUSAL, (), None)
        if status is AnswerStatus.ANSWERED:
            return AnswerClassification(
                AnswerOutcome.FALSE_ANSWER, (REASON_ANSWERED_NEGATIVE,), None
            )
        return AnswerClassification(AnswerOutcome.INVALID, (f"status={status.value}",), None)

    hit = citation_hit(question, answer)
    if status is AnswerStatus.NOT_FOUND:
        return AnswerClassification(AnswerOutcome.ABSTAINED, (REASON_NOT_FOUND,), hit)
    if status is not AnswerStatus.ANSWERED:
        return AnswerClassification(AnswerOutcome.INVALID, (f"status={status.value}",), hit)

    miss = () if hit else (REASON_CITATION_MISS,)
    if not question.expected_facts:
        return AnswerClassification(
            AnswerOutcome.NEEDS_LABEL, (REASON_NO_EXPECTED_FACTS, *miss), hit
        )
    matches = match_fact_groups(
        question.expected_facts, strip_citation_markers(answer.answer_text)
    )
    missing = tuple(i for i, m in enumerate(matches) if not m.matched)
    reasons = miss + (
        (f"{REASON_MISSING_FACT_GROUPS}={list(missing)}",) if missing else ()
    )
    outcome = AnswerOutcome.CORRECT if not reasons else AnswerOutcome.WRONG
    return AnswerClassification(outcome, reasons, hit, matches, missing)


def lexical_citation_check(
    answer_text: str,
    cited_texts: Sequence[str],
    fact_groups: FactGroups,
    *,
    answered: bool,
) -> LexicalCheck:
    """Check that the answer's numbers and matched facts occur in the cited chunks.

    Checked items: every number in ``answer_text`` (:func:`find_numbers`)
    and every fact alternative that matches the answer (first matching
    alternative per group). Each must occur (:func:`fact_matches`) in the
    cited chunk texts joined together.

    Known limitation: the check uses the UNION of all cited chunks, not the
    chunks cited by each sentence, so a sentence citing the wrong source
    still passes if another cited chunk holds the item. It also cannot judge
    claims that carry no number and no labelled fact.

    Returns:
        ``not_applicable`` when not ``answered``; ``not_checkable`` when there
        is nothing to check; else ``supported`` or ``unsupported`` (with the
        missing items).
    """
    if not answered:
        return LexicalCheck(LexicalResult.NOT_APPLICABLE)
    text = strip_citation_markers(answer_text)
    tokens: dict[str, str] = {}
    for item in find_numbers(text):
        tokens.setdefault(normalize_match_text(item), item)
    for match in match_fact_groups(fact_groups, text):
        if match.alternative is not None:
            tokens.setdefault(normalize_match_text(match.alternative), match.alternative)
    checked = tuple(tokens.values())
    if not checked:
        return LexicalCheck(LexicalResult.NOT_CHECKABLE)
    cited = "\n".join(cited_texts)
    missing = tuple(item for item in checked if not fact_matches(item, cited))
    result = LexicalResult.UNSUPPORTED if missing else LexicalResult.SUPPORTED
    return LexicalCheck(result, checked, missing)


def cited_texts(answer: RagAnswer) -> tuple[str, ...]:
    """Chunk text of every cited source, in citation order.

    Raises:
        ValueError: ``answer.source_texts`` is not aligned with ``answer.sources``.
    """
    if len(answer.source_texts) != len(answer.sources):
        raise ValueError(
            f"source_texts has {len(answer.source_texts)} entries for "
            f"{len(answer.sources)} sources"
        )
    return tuple(answer.source_texts[c.source_number - 1] for c in answer.citations)


def lexical_check_for(question: GoldenQuestion, answer: RagAnswer) -> LexicalCheck:
    """:func:`lexical_citation_check` for one RAG answer and its question's facts."""
    answered = answer.status is AnswerStatus.ANSWERED
    return lexical_citation_check(
        answer.answer_text,
        cited_texts(answer) if answered else (),
        question.expected_facts,
        answered=answered,
    )
