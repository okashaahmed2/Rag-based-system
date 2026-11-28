"""Check that every expected fact of a golden set occurs on an expected page.

Read only: nothing is written, no store is opened, no model or LLM is used.
For each answerable question with ``expected_facts`` the expected pages are
extracted from the corpus PDFs (matched by ``doc_id``) and cleaned exactly as
ingestion cleans them (``extract_pdf`` -> ``clean_pages`` ->
``remove_repeated_headers_footers``); every alternative of every group is
then looked up with ``fact_matches`` on each expected page.

Output per alternative: ``FOUND p.N[,M]`` or ``NOT FOUND``; a group is OK
when at least one alternative is found. Question text is never printed.

Exit codes: 0 every group found; 1 at least one group has no alternative on
an expected page; 2 setup error (invalid golden set, missing corpus folder,
expected doc_id not in the corpus, unreadable PDF).

Usage::

    .venv\\Scripts\\python.exe scripts\\check_expected_facts.py GOLDEN_FILE [--corpus DIR]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_pipeline.cleaning import clean_pages, remove_repeated_headers_footers
from rag_pipeline.config import PROJECT_ROOT
from rag_pipeline.evaluation import GoldenQuestion, GoldenSetError, fact_matches, load_golden_set
from rag_pipeline.extraction import PdfExtractionError, compute_file_doc_id, extract_pdf

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "eval" / "corpus"

EXIT_OK = 0
EXIT_MISSING = 1
EXIT_SETUP = 2


class SetupError(Exception):
    """The golden set or the corpus cannot be used."""


def out(line: str = "") -> None:
    sys.stdout.write(line + "\n")


def corpus_index(corpus_dir: Path) -> dict[str, Path]:
    """``doc_id -> PDF path`` for every ``*.pdf`` in ``corpus_dir`` (first name wins)."""
    if not corpus_dir.is_dir():
        raise SetupError(f"Corpus folder not found: {corpus_dir}")
    index: dict[str, Path] = {}
    pdfs = sorted(
        (p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )
    for pdf in pdfs:
        index.setdefault(compute_file_doc_id(pdf), pdf)
    return index


def cleaned_pages(path: Path) -> dict[int, str]:
    """``page_number -> cleaned text``, cleaned the same way as ingestion."""
    extracted = extract_pdf(path)
    pages = remove_repeated_headers_footers(clean_pages(extracted.pages)).pages
    return {page.page_number: page.text for page in pages}


def check_question(
    question: GoldenQuestion,
    index: dict[str, Path],
    cache: dict[str, dict[int, str]],
) -> tuple[list[str], int]:
    """Report lines and the number of groups without any found alternative."""
    expected_pages: list[tuple[int, str]] = []
    for source in question.expected:
        path = index.get(source.doc_id)
        if path is None:
            raise SetupError(
                f"{question.id}: doc_id {source.doc_id[:12]} ({source.filename}) is not in the corpus"
            )
        if source.doc_id not in cache:
            try:
                cache[source.doc_id] = cleaned_pages(path)
            except PdfExtractionError as exc:
                raise SetupError(f"{question.id}: cannot extract {path.name}: {exc}") from exc
        pages = cache[source.doc_id]
        for page in source.pages:
            if page not in pages:
                raise SetupError(f"{question.id}: {path.name} has no page {page}")
            expected_pages.append((page, pages[page]))

    where = ", ".join(f"{s.filename} p.{','.join(map(str, s.pages))}" for s in question.expected)
    lines = [f"{question.id} [{where}]"]
    if not question.expected_facts:
        lines.append("  (no expected_facts)")
        return lines, 0
    missing_groups = 0
    for number, group in enumerate(question.expected_facts):
        found_any = False
        alt_lines: list[str] = []
        for alternative in group:
            found = [page for page, text in expected_pages if fact_matches(alternative, text)]
            found_any = found_any or bool(found)
            verdict = f"FOUND p.{','.join(map(str, found))}" if found else "NOT FOUND"
            alt_lines.append(f"    {alternative!r}: {verdict}")
        missing_groups += 0 if found_any else 1
        lines.append(f"  group {number}: {'OK' if found_any else 'MISSING'}")
        lines += alt_lines
    return lines, missing_groups


def run(golden_path: Path, corpus_dir: Path) -> int:
    """Check every answerable question; print the report; return the exit code."""
    try:
        questions = load_golden_set(golden_path)
        index = corpus_index(corpus_dir)
        cache: dict[str, dict[int, str]] = {}
        reports = [check_question(q, index, cache) for q in questions if q.is_answerable]
    except (GoldenSetError, SetupError, OSError) as exc:
        out(f"ERROR: {exc}")
        return EXIT_SETUP

    total_groups = sum(len(q.expected_facts) for q in questions if q.is_answerable)
    missing = sum(count for _, count in reports)
    with_facts = sum(1 for q in questions if q.is_answerable and q.expected_facts)
    for lines, _ in reports:
        for line in lines:
            out(line)
    out()
    out(
        f"Summary: {len(reports)} answerable question(s), {with_facts} with expected_facts, "
        f"{total_groups} group(s), {missing} group(s) without a found alternative"
    )
    return EXIT_MISSING if missing else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description="Check expected_facts against the corpus pages.")
    parser.add_argument("golden", type=Path, help="golden set JSONL file")
    parser.add_argument(
        "--corpus", type=Path, default=DEFAULT_CORPUS, help=f"default: {DEFAULT_CORPUS}"
    )
    args = parser.parse_args(argv)
    return run(args.golden, args.corpus)


if __name__ == "__main__":
    sys.exit(main())
