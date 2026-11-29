"""Phase 13 Step D1: Vercel static deploy config in web/ (no deploy in tests)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from rag_pipeline.config import PROJECT_ROOT

WEB_DIR = PROJECT_ROOT / "web"
VERCEL_JSON = WEB_DIR / "vercel.json"
VERCEL_IGNORE = WEB_DIR / ".vercelignore"

EXPECTED_PERMISSIONS = (
    "microphone=(self), camera=(), geolocation=(), payment=(), usb=(), serial=(), "
    "bluetooth=(), midi=(), magnetometer=(), gyroscope=(), accelerometer=(), "
    "display-capture=(), browsing-topics=()"
)


def vercel_config() -> dict:
    return json.loads(VERCEL_JSON.read_text(encoding="utf-8"))


def header_map() -> dict[str, str]:
    (rule,) = vercel_config()["headers"]
    return {item["key"]: item["value"] for item in rule["headers"]}


def meta_csp() -> str:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', html)
    assert match is not None
    return match.group(1)


def directives(policy: str) -> dict[str, str]:
    parts = [p.strip() for p in policy.split(";") if p.strip()]
    return {p.split()[0]: " ".join(p.split()[1:]) for p in parts}


def test_vercel_json_is_valid_static_config() -> None:
    config = vercel_config()

    assert set(config) == {"$schema", "framework", "headers"}
    assert config["$schema"] == "https://openapi.vercel.sh/vercel.json"
    assert config["framework"] is None  # "Other": no framework, no build
    for key in ("functions", "builds", "rewrites", "redirects", "routes", "buildCommand"):
        assert key not in config, key
    (rule,) = config["headers"]
    assert rule["source"] == "/(.*)"  # every path
    assert set(rule) == {"source", "headers"}


def test_exactly_the_four_security_headers() -> None:
    headers = header_map()

    assert set(headers) == {
        "Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy", "Permissions-Policy",
    }
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["Permissions-Policy"] == EXPECTED_PERMISSIONS


def test_permissions_policy_allows_only_the_microphone_for_self() -> None:
    entries = dict(item.split("=", 1) for item in header_map()["Permissions-Policy"].split(", "))

    assert entries.pop("microphone") == "(self)"
    assert entries and all(value == "()" for value in entries.values())
    assert {"camera", "geolocation"} <= set(entries)


def test_csp_header_equals_the_meta_policy_plus_frame_ancestors() -> None:
    header = directives(header_map()["Content-Security-Policy"])
    meta = directives(meta_csp())

    assert header.pop("frame-ancestors") == "'none'"
    assert header == meta
    assert meta["connect-src"] == "'self' https://*.trycloudflare.com"
    assert "frame-ancestors" not in meta  # ignored in a meta tag, so only in the header


def test_vercelignore_excludes_tests() -> None:
    lines = [l.strip() for l in VERCEL_IGNORE.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith("#")]

    assert "tests/" in lines
    for needed in ("index.html", "app.js", "styles.css", "config.js", "js", "js/", "vercel.json"):
        assert needed not in lines, needed


class _Assets(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key in ("src", "href") and value is not None and not value.startswith("data:"):
                self.urls.append(value)


def _imports(path: Path) -> list[str]:
    pattern = re.compile(r"""^\s*import\s[^;]*?from\s+["']([^"']+)["']""", re.MULTILINE)
    return pattern.findall(path.read_text(encoding="utf-8"))


def test_index_needs_no_file_outside_web() -> None:
    """Every asset and module import resolves to a file inside web/ (Root Directory)."""
    parser = _Assets()
    parser.feed((WEB_DIR / "index.html").read_text(encoding="utf-8"))
    pending = [WEB_DIR / url for url in parser.urls]
    seen: set[Path] = set()
    root = WEB_DIR.resolve()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        assert path.is_relative_to(root), path
        assert path.is_file(), path
        if path.suffix == ".js":
            pending.extend(path.parent / spec for spec in _imports(path))

    names = {p.relative_to(root).as_posix() for p in seen}
    assert names == {"styles.css", "app.js", "config.js", "js/api.js", "js/admin.js"}
    assert not any(n.startswith("tests/") for n in names)  # tests are not needed to serve


def test_vercel_files_hold_no_secret_or_backend_address() -> None:
    for path in (VERCEL_JSON, VERCEL_IGNORE):
        text = path.read_text(encoding="utf-8")
        assert "scrypt$" not in text and "password" not in text.lower()
        assert "127.0.0.1" not in text and "localhost" not in text
