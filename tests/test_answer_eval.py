"""Tests for rag_pipeline.answer_eval (pure: hand-built RagAnswer objects)."""

from __future__ import annotations

from typing import Any

import pytest

from rag_pipeline import answering
from rag_pipeline.answer_eval import (
    CITATION_MARKER,
    AnswerOutcome,
    LexicalCheck,
    LexicalResult,
    citation_hit,
    cited_texts,
    classify_answer,
    find_numbers,
    lexical_check_for,
    lexical_citation_check,
    strip_citation_markers,
)
from rag_pipeline.answering import NOT_FOUND_MESSAGE, AnswerStatus, Citation, RagAnswer
from rag_pipeline.evaluation import ExpectedSource, FactGroupMatch, GoldenQuestion

DOC_A = "a" * 64
DOC_B = "b" * 64


def golden(
    expected_pages: tuple[int, ...] = (9,),
    facts: tuple[tuple[str, ...], ...] = (("outlook",), ("0.246",)),
    negative: bool = False,
) -> GoldenQuestion:
    return GoldenQuestion(
        id="q06",
        question="QUESTION-SECRET",
        expected=() if negative else (ExpectedSource(DOC_A, "lecture.pdf", expected_pages),),
        tags=("fact",),
        notes=None,
        line_number=1,
        expected_facts=() if negative else facts,
    )


def source(n: int, doc_id: str = DOC_A, page: int = 9) -> Citation:
    return Citation(n, doc_id, f"{doc_id[0]}.pdf", page, n, 0.5)


def rag(
    status: AnswerStatus = AnswerStatus.ANSWERED,
    text: str = "Outlook wins with 0.246 [S1].",
    sources: tuple[Citation, ...] = (source(1), source(2, DOC_B, 3)),
    cited: tuple[int, ...] = (1,),
    texts: tuple[str, ...] | None = None,
    **overrides: Any,
) -> RagAnswer:
    if status is AnswerStatus.NOT_FOUND:
        text, cited = NOT_FOUND_MESSAGE, ()
    fields: dict[str, Any] = dict(
        status=status,
        answer_text=text,
        citations=tuple(sources[n - 1] for n in cited),
        sources=sources,
        invalid_citations=(),
        top_k=5,
        llm_called=True,
        prompt_tokens=100,
        completion_tokens=10,
        load_seconds=0.1,
        prompt_eval_seconds=0.2,
        eval_seconds=0.3,
        total_seconds=0.6,
        truncated=False,
        thinking_leaked=False,
        source_texts=texts
        if texts is not None
        else ("Outlook has gain 0.246; Humidity 0.151.", "Other chunk about wind 0.048."),
    )
    fields.update(overrides)
    return RagAnswer(**fields)


# --------------------------------------------------------------------------- helpers


def test_citation_marker_pattern_is_the_one_answering_uses() -> None:
    assert CITATION_MARKER.pattern == answering._CITATION_GROUP.pattern
    assert CITATION_MARKER.flags == answering._CITATION_GROUP.flags


def test_strip_citation_markers() -> None:
    assert strip_citation_markers("A [S1]. B [S1, S3][s2].") == "A  . B   ."
    assert strip_citation_markers("ref [12] stays") == "ref [12] stays"


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("Gain 0.246 [S1] and 0.151 [S2, S3].", ("0.246", "0.151")),
        ("No numbers here [S12].", ()),
        ("Price 11.5 million, i.e. 11.5.", ("11.5",)),
        ("(82.6) vs 79.9%", ("82.6", "79.9")),
        ("L2 norm, 3b model, x86", ()),
        ("1,000 points", ("1", "000")),
        ("-0.3 drop", ("0.3",)),
    ],
)
def test_find_numbers(text: str, numbers: tuple[str, ...]) -> None:
    assert find_numbers(text) == numbers


def test_citation_hit_doc_and_page() -> None:
    q = golden(expected_pages=(9,))

    assert citation_hit(q, rag(cited=(1,))) is True
    assert citation_hit(q, rag(cited=(2,))) is False
    assert citation_hit(q, rag(sources=(source(1, DOC_A, 8),), cited=(1,), texts=("t",))) is False
    assert citation_hit(golden(negative=True), rag()) is None


# --------------------------------------------------------------------------- classify: answerable


def test_answered_with_hit_and_all_facts_is_correct() -> None:
    result = classify_answer(golden(), rag())

    assert result.outcome is AnswerOutcome.CORRECT
    assert result.reasons == () and result.citation_hit is True
    assert result.fact_matches == (FactGroupMatch(True, "outlook"), FactGroupMatch(True, "0.246"))
    assert result.missing_fact_groups == ()


def test_markers_are_removed_before_fact_matching() -> None:
    # "S1" must not create a fact match, and "0.246[S1]" must still match "0.246".
    q = golden(facts=(("0.246",), ("s1",)))
    result = classify_answer(q, rag(text="Outlook 0.246[S1]."))

    assert result.outcome is AnswerOutcome.WRONG
    assert result.reasons == ("missing_fact_groups=[1]",)
    assert result.fact_matches[0] == FactGroupMatch(True, "0.246")


def test_missing_fact_group_is_wrong() -> None:
    result = classify_answer(golden(), rag(text="Outlook wins [S1]."))

    assert result.outcome is AnswerOutcome.WRONG
    assert result.reasons == ("missing_fact_groups=[1]",)
    assert result.missing_fact_groups == (1,)
    assert result.citation_hit is True


def test_citation_miss_is_wrong_even_with_all_facts() -> None:
    result = classify_answer(golden(), rag(text="Outlook wins with 0.246 [S2].", cited=(2,)))

    assert result.outcome is AnswerOutcome.WRONG
    assert result.reasons == ("citation_miss",)


def test_citation_miss_and_missing_facts_both_reported() -> None:
    result = classify_answer(golden(), rag(text="Humidity [S2].", cited=(2,)))

    assert result.outcome is AnswerOutcome.WRONG
    assert result.reasons == ("citation_miss", "missing_fact_groups=[0, 1]")


def test_answered_without_facts_needs_label() -> None:
    result = classify_answer(golden(facts=()), rag())
    assert result.outcome is AnswerOutcome.NEEDS_LABEL
    assert result.reasons == ("no_expected_facts",) and result.citation_hit is True

    miss = classify_answer(golden(facts=()), rag(cited=(2,)))
    assert miss.outcome is AnswerOutcome.NEEDS_LABEL
    assert miss.reasons == ("no_expected_facts", "citation_miss")


def test_not_found_on_answerable_is_abstained() -> None:
    result = classify_answer(golden(), rag(AnswerStatus.NOT_FOUND))

    assert result.outcome is AnswerOutcome.ABSTAINED
    assert result.reasons == ("not_found",) and result.citation_hit is False


@pytest.mark.parametrize(
    "status", [AnswerStatus.NO_CITATIONS, AnswerStatus.BAD_CITATIONS, AnswerStatus.EMPTY]
)
def test_unusable_statuses_on_answerable_are_invalid(status: AnswerStatus) -> None:
    result = classify_answer(golden(), rag(status, cited=()))

    assert result.outcome is AnswerOutcome.INVALID
    assert result.reasons == (f"status={status.value}",)


# --------------------------------------------------------------------------- classify: negative


def test_negative_not_found_is_correct_refusal() -> None:
    result = classify_answer(golden(negative=True), rag(AnswerStatus.NOT_FOUND))

    assert result.outcome is AnswerOutcome.CORRECT_REFUSAL
    assert result.reasons == () and result.citation_hit is None


def test_negative_answered_is_false_answer() -> None:
    result = classify_answer(golden(negative=True), rag())

    assert result.outcome is AnswerOutcome.FALSE_ANSWER
    assert result.reasons == ("answered_negative",)


@pytest.mark.parametrize(
    "status", [AnswerStatus.NO_CITATIONS, AnswerStatus.BAD_CITATIONS, AnswerStatus.EMPTY]
)
def test_negative_other_status_is_invalid(status: AnswerStatus) -> None:
    result = classify_answer(golden(negative=True), rag(status, cited=()))

    assert result.outcome is AnswerOutcome.INVALID
    assert result.reasons == (f"status={status.value}",)


# --------------------------------------------------------------------------- lexical check


def test_lexical_supported_numbers_and_facts() -> None:
    check = lexical_citation_check(
        "Outlook wins with 0.246 [S1].",
        ["Outlook has gain 0.246; Humidity 0.151."],
        (("outlook",), ("0.246",)),
        answered=True,
    )

    assert check == LexicalCheck(LexicalResult.SUPPORTED, ("0.246", "outlook"), ())


def test_lexical_unsupported_lists_missing_tokens() -> None:
    check = lexical_citation_check(
        "Outlook wins with 0.25 and 0.246 [S1].",
        ["Outlook has gain 0.246."],
        (("outlook",),),
        answered=True,
    )

    assert check.result is LexicalResult.UNSUPPORTED
    assert check.missing_tokens == ("0.25",)


def test_lexical_number_must_match_whole() -> None:
    check = lexical_citation_check("Gain is 0.24 [S1].", ["Gain 0.246."], (), answered=True)

    assert check.result is LexicalResult.UNSUPPORTED and check.missing_tokens == ("0.24",)


def test_lexical_marker_numbers_are_ignored() -> None:
    check = lexical_citation_check("Trees split data [S3].", ["anything"], (), answered=True)

    assert check == LexicalCheck(LexicalResult.NOT_CHECKABLE)


def test_lexical_uses_union_of_cited_chunks() -> None:
    check = lexical_citation_check(
        "Outlook 0.246 [S1]. Wind 0.048 [S1].",
        ["Outlook 0.246", "Wind 0.048"],
        (),
        answered=True,
    )

    assert check.result is LexicalResult.SUPPORTED  # known limitation: not per sentence


def test_lexical_only_matched_alternatives_are_checked() -> None:
    check = lexical_citation_check(
        "Decision tree [S1].", ["A decision tree."], (("single tree", "decision tree"),), answered=True
    )

    assert check == LexicalCheck(LexicalResult.SUPPORTED, ("decision tree",), ())


def test_lexical_not_applicable_when_not_answered() -> None:
    assert lexical_citation_check("0.246", ["x"], (), answered=False) == LexicalCheck(
        LexicalResult.NOT_APPLICABLE
    )


def test_lexical_check_for_uses_cited_chunks_only() -> None:
    # 0.048 is only in source 2, which is not cited.
    answer = rag(text="Wind has 0.048 [S1].", cited=(1,))

    check = lexical_check_for(golden(facts=(("wind",),)), answer)

    assert check.result is LexicalResult.UNSUPPORTED
    assert check.missing_tokens == ("0.048", "wind")


def test_lexical_check_for_not_answered() -> None:
    assert lexical_check_for(golden(), rag(AnswerStatus.NOT_FOUND)).result is (
        LexicalResult.NOT_APPLICABLE
    )
    assert lexical_check_for(golden(), rag(AnswerStatus.NO_CITATIONS, cited=())).result is (
        LexicalResult.NOT_APPLICABLE
    )


def test_q12_like_fact_in_answer_but_not_in_cited_chunk() -> None:
    """The answer states the right fact but cites a chunk that does not hold it."""
    q = golden(expected_pages=(22,), facts=(("initial centroid", "initialization"),))
    answer = rag(
        text="K-Means++ improves the initialization of centroids [S2].",
        sources=(source(1, DOC_A, 22), source(2, DOC_A, 30)),
        cited=(2,),
        texts=("K-Means++ smarter initialization deta hai.", "Comparison table of SVM and KNN."),
    )

    result = classify_answer(q, answer)
    check = lexical_check_for(q, answer)

    assert result.outcome is AnswerOutcome.WRONG
    assert result.citation_hit is False and result.reasons == ("citation_miss",)
    assert check.result is LexicalResult.UNSUPPORTED
    assert check.missing_tokens == ("initialization",)


def test_cited_texts_aligned_with_sources() -> None:
    answer = rag(cited=(2,))
    assert cited_texts(answer) == ("Other chunk about wind 0.048.",)

    with pytest.raises(ValueError, match="source_texts has 1 entries for 2 sources"):
        cited_texts(rag(texts=("only one",)))
