"""Replace a file's local paths in a message by its file name.

Used wherever an error text leaves the log and is stored or returned: the
``documents`` table ``error_message`` (:mod:`rag_pipeline.ingestion`) and
the per-file errors of a job summary (:mod:`rag_pipeline.api.jobs`). Logs
keep the full text.

Moved unchanged from ``api/jobs.py`` (Phase 12 Step B): same variants, same
order, same result.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def path_variants(path: Path) -> list[str]:
    """Spellings of ``path`` and its folder to hide, longest first.

    ``str(path)`` and its resolved form, plus their parent folders when those
    are absolute (a relative parent such as ``.`` or ``inbox`` could match
    ordinary words in the message).
    """
    variants = {str(path)}
    parents = [path.parent]
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not resolve %s while removing paths: %s", path.name, exc)
    else:
        variants.add(str(resolved))
        parents.append(resolved.parent)
    variants.update(str(parent) for parent in parents if parent.is_absolute())
    variants.discard(path.name)
    variants.discard("")
    return sorted(variants, key=len, reverse=True)


def replace_paths(text: str, path: Path) -> str:
    """``text`` with every full path / folder spelling of ``path`` replaced by its file name."""
    for variant in path_variants(path):
        text = text.replace(variant, path.name)
    return text
