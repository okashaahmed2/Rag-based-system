"""Create the RAG_ADMIN_PASSWORD_HASH line for a new admin password.

Usage (PowerShell, project root)::

    .venv\\Scripts\\python.exe scripts\\make_admin_hash.py

Asks for the password twice (input hidden, getpass), refuses fewer than 12
characters or a mismatch, and prints ONLY the line
``RAG_ADMIN_PASSWORD_HASH=scrypt$...`` to stdout for you to paste into
``.env``. Prompts and errors go to stderr. It never writes ``.env`` or any
other file, and never prints or logs the password.

Exit codes: 0 ok, 1 refused (too short, mismatch or no input).
"""

from __future__ import annotations

import getpass
import sys
from collections.abc import Callable

from rag_pipeline.api.admin import make_password_hash

MIN_PASSWORD_CHARS = 12
ENV_NAME = "RAG_ADMIN_PASSWORD_HASH"
EXIT_OK = 0
EXIT_REFUSED = 1

#: ``read_password(prompt) -> password`` (getpass.getpass; tests inject one).
PasswordReader = Callable[[str], str]


def check_passwords(first: str, second: str) -> str | None:
    """The reason to refuse, or ``None`` if the password is acceptable."""
    if first != second:
        return "the two passwords do not match"
    if len(first) < MIN_PASSWORD_CHARS:
        return f"the password must be at least {MIN_PASSWORD_CHARS} characters"
    return None


def main(read_password: PasswordReader = getpass.getpass) -> int:
    """Ask twice, then print the settings line; see the module docstring."""
    try:
        first = read_password("Admin password: ")
        second = read_password("Repeat password: ")
    except (EOFError, KeyboardInterrupt):
        sys.stderr.write("ERROR: no password entered\n")
        return EXIT_REFUSED
    problem = check_passwords(first, second)
    if problem is not None:
        sys.stderr.write(f"ERROR: {problem}; nothing printed\n")
        return EXIT_REFUSED
    sys.stdout.write(f"{ENV_NAME}={make_password_hash(first)}\n")
    sys.stdout.flush()
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
