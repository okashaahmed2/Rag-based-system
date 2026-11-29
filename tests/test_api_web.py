"""Phase 13 Step A: the static web UI served at /ui (and GET / -> /ui/).

Through the real app (tmp_path stores, stub model, mocked Ollama). The UI
files are the real ``web/`` folder of the project.
"""

from __future__ import annotations

import asyncio
import mimetypes
import re
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount

from rag_pipeline.api.app import UI_PATH, WebUiDirError, create_app
from rag_pipeline.config import PROJECT_ROOT, Settings
from tests.test_api_app import ClientFactory, SpyLoader, ollama_ok, settings_for

WEB_DIR = PROJECT_ROOT / "web"
#: A line of pyproject.toml that must never come back from /ui.
PYPROJECT_MARKER = b"[project]"


@pytest.fixture(autouse=True)
def clear_chroma_system_cache() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_app(tmp_path: Path, **overrides: Any) -> Any:
    values: dict[str, Any] = {
        "inbox_dir": tmp_path / "in",
        "processed_dir": tmp_path / "out" / "processed",
        "failed_dir": tmp_path / "out" / "failed",
        "needs_ocr_dir": tmp_path / "out" / "needs_ocr",
    }
    values.update(overrides)
    settings = settings_for(tmp_path, **values)
    settings.inbox_dir.mkdir(parents=True, exist_ok=True)
    return create_app(
        settings,
        model_loader=SpyLoader(),
        http_client_factory=ClientFactory(ollama_ok()),
        configure_logging=False,
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(make_app(tmp_path)) as test_client:
        yield test_client


def raw_get(app: Any, path: str, raw_path: bytes, host: str = "127.0.0.1") -> tuple[int, bytes]:
    """One GET straight through ASGI: the path reaches the app exactly as given."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": raw_path,
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", host.encode())],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    asyncio.run(app(scope, receive, send))
    status = int(next(m for m in sent if m["type"] == "http.response.start")["status"])
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body


# --- serving -----------------------------------------------------------------------


def test_ui_index_is_html(client: TestClient) -> None:
    response = client.get("/ui/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>Document Q&amp;A</title>" in response.text


@pytest.mark.parametrize(
    "path",
    ["/ui/app.js", "/ui/js/api.js", "/ui/js/admin.js", "/ui/config.js", "/ui/tests/api.test.mjs"],
)
def test_scripts_are_text_javascript(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0].strip() == "text/javascript"


def test_stylesheet_is_css(client: TestClient) -> None:
    response = client.get("/ui/styles.css")

    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0].strip() == "text/css"


@pytest.fixture()
def broken_registry() -> Iterator[None]:
    """Simulate a Windows registry that maps .js / .css to text/plain."""
    mimetypes.add_type("text/plain", ".js")
    mimetypes.add_type("text/plain", ".mjs")
    mimetypes.add_type("text/plain", ".css")
    yield
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("text/css", ".css")


def test_content_types_do_not_depend_on_the_registry(
    tmp_path: Path, broken_registry: None
) -> None:
    assert mimetypes.guess_type("x.js")[0] == "text/plain"  # the broken state is real

    with TestClient(make_app(tmp_path)) as test_client:
        js = test_client.get("/ui/app.js").headers["content-type"]
        css = test_client.get("/ui/styles.css").headers["content-type"]

    assert js.split(";")[0] == "text/javascript"
    assert css.split(";")[0] == "text/css"


def test_root_redirects_to_ui(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/ui/"


def test_ui_without_slash_redirects(client: TestClient) -> None:
    response = client.get("/ui", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"].endswith("/ui/")


def test_unknown_ui_file_is_404(client: TestClient) -> None:
    assert client.get("/ui/nothing").status_code == 404
    assert client.get("/ui/nothing.js").status_code == 404


def test_bad_host_on_ui_is_400(client: TestClient) -> None:
    response = client.get("/ui/", headers={"Host": "evil.example"})

    assert response.status_code == 400
    assert response.text == "Invalid host header"


def test_bad_host_on_root_is_400(client: TestClient) -> None:
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400


# --- path traversal ----------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "/ui/../pyproject.toml",
        "/ui/%2e%2e/pyproject.toml",
        "/ui/%2E%2E/pyproject.toml",
        "/ui/..%2fpyproject.toml",
        "/ui/..%5cpyproject.toml",
        "/ui/js/../../pyproject.toml",
    ],
)
def test_traversal_through_the_client_never_returns_the_file(
    client: TestClient, url: str
) -> None:
    response = client.get(url)

    assert PYPROJECT_MARKER not in response.content
    assert response.status_code in (404, 400)


@pytest.mark.parametrize(
    ("path", "raw_path"),
    [
        ("/ui/../pyproject.toml", b"/ui/../pyproject.toml"),
        ("/ui/../pyproject.toml", b"/ui/%2e%2e/pyproject.toml"),
        ("/ui/..\\pyproject.toml", b"/ui/..%5cpyproject.toml"),
        ("/ui/js/../../pyproject.toml", b"/ui/js/%2e%2e/%2e%2e/pyproject.toml"),
        ("/ui/..\\..\\pyproject.toml", b"/ui/..%5c..%5cpyproject.toml"),
        (f"/ui/{PROJECT_ROOT / 'pyproject.toml'}", b"/ui/abs"),
    ],
)
def test_traversal_with_decoded_paths_never_returns_the_file(
    tmp_path: Path, path: str, raw_path: bytes
) -> None:
    """The decoded path as uvicorn hands it to the app (no client-side normalisation)."""
    status, body = raw_get(make_app(tmp_path), path, raw_path)

    assert PYPROJECT_MARKER not in body
    assert status == 404


# --- startup and settings ----------------------------------------------------------


def test_missing_web_dir_stops_create_app(tmp_path: Path) -> None:
    missing = tmp_path / "no-web-here"

    with pytest.raises(WebUiDirError, match="RAG_WEB_DIR"):
        make_app(tmp_path, web_dir=missing)


def test_web_dir_that_is_a_file_stops_create_app(tmp_path: Path) -> None:
    file = tmp_path / "web"
    file.write_text("not a folder", encoding="utf-8")

    with pytest.raises(WebUiDirError):
        make_app(tmp_path, web_dir=file)


def test_web_dir_default_and_relative_resolution(tmp_path: Path) -> None:
    assert Settings(_env_file=None).web_dir == PROJECT_ROOT / "web"
    assert Settings(_env_file=None, project_root=tmp_path, web_dir=Path("ui")).web_dir == (
        tmp_path / "ui"
    )


def test_web_dir_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_WEB_DIR", str(tmp_path / "w"))

    assert Settings(_env_file=None).web_dir == tmp_path / "w"


def test_ui_comes_from_the_configured_folder(tmp_path: Path) -> None:
    other = tmp_path / "other-web"
    other.mkdir()
    (other / "index.html").write_text("<p>other</p>", encoding="utf-8")

    with TestClient(make_app(tmp_path, web_dir=other)) as test_client:
        assert test_client.get("/ui/").text == "<p>other</p>"


# --- nothing else changed ----------------------------------------------------------


def test_api_routes_unchanged_and_ui_mounted_last(tmp_path: Path) -> None:
    app = make_app(tmp_path)

    api = {(r.path, tuple(sorted(r.methods))) for r in app.routes if isinstance(r, APIRoute)}
    assert api == {
        ("/", ("GET",)),
        ("/documents", ("GET",)),
        ("/upload", ("POST",)),
        ("/health", ("GET",)),
        ("/ingest/scan", ("POST",)),
        ("/ingest", ("POST",)),
        ("/status/{job_id}", ("GET",)),
        ("/query", ("POST",)),
    }
    last = app.routes[-1]
    assert isinstance(last, Mount)
    assert last.path == UI_PATH


def test_middleware_order_unchanged(tmp_path: Path) -> None:
    """Outer -> inner (Phase 13 C1 added the exposure gate; CORS only when configured)."""
    app = make_app(tmp_path)

    assert [m.cls.__name__ for m in app.user_middleware] == [
        "TrustedHostMiddleware",
        "ExposureGateMiddleware",
        "BodySizeLimitMiddleware",
    ]


def test_docs_stay_off(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_root_redirect_is_not_in_the_schema(tmp_path: Path) -> None:
    app = make_app(tmp_path, api_docs_enabled=True)

    assert "/" not in app.openapi()["paths"]


def test_health_unchanged(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert set(response.json()) == {
        "status", "embedding_model", "collection", "documents", "active_job", "ollama",
    }


def test_query_422_shape_unchanged(client: TestClient) -> None:
    response = client.post("/query", json={"question": "   "})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    assert all(set(item) == {"loc", "msg", "type"} for item in detail)


# --- the web files themselves ------------------------------------------------------

#: APIs that turn data into markup or code. None may appear anywhere in web/.
FORBIDDEN = {
    "innerHTML": re.compile(r"innerHTML"),
    "outerHTML": re.compile(r"outerHTML"),
    "insertAdjacentHTML": re.compile(r"insertAdjacentHTML"),
    "document.write": re.compile(r"document\s*\.\s*write"),
    "eval": re.compile(r"\beval\b"),
    "new Function": re.compile(r"new\s+Function\b"),
    "setTimeout with a string": re.compile(r"setTimeout\s*\(\s*['\"`]"),
    # Nothing is stored in the browser (the admin password will live in memory only).
    "localStorage": re.compile(r"localStorage"),
    "sessionStorage": re.compile(r"sessionStorage"),
    "document.cookie": re.compile(r"document\s*\.\s*cookie"),
    # Step B2: nothing (and so never the admin password) goes to the console.
    "console": re.compile(r"\bconsole\s*\."),
}


def web_source_files(folder: Path = WEB_DIR) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix in {".js", ".mjs", ".html"}
    )


def forbidden_hits(folder: Path) -> dict[str, list[str]]:
    """Forbidden API name -> files (relative to ``folder``) that contain it."""
    hits: dict[str, list[str]] = {}
    for path in web_source_files(folder):
        text = path.read_text(encoding="utf-8")
        for name, pattern in FORBIDDEN.items():
            if pattern.search(text):
                hits.setdefault(name, []).append(path.relative_to(folder).as_posix())
    return hits


def test_the_scan_catches_every_forbidden_api(tmp_path: Path) -> None:
    samples = {
        "innerHTML": "el.innerHTML = data;",
        "outerHTML": "el.outerHTML = data;",
        "insertAdjacentHTML": "el.insertAdjacentHTML('beforeend', data);",
        "document.write": "document.write(data);",
        "eval": "eval(data);",
        "new Function": "const f = new Function(data);",
        "setTimeout with a string": "setTimeout('run()', 5);",
        "localStorage": "localStorage.setItem('k', v);",
        "sessionStorage": "window.sessionStorage.getItem('k');",
        "document.cookie": "document.cookie = 'a=b';",
        "console": "console.log(secret);",
    }
    for index, (name, line) in enumerate(samples.items()):
        (tmp_path / f"f{index}.js").write_text(line, encoding="utf-8")
    (tmp_path / "ok.js").write_text("const eval_seconds = 1; el.textContent = x;", "utf-8")

    hits = forbidden_hits(tmp_path)

    assert set(hits) == set(FORBIDDEN)
    assert all("ok.js" not in files for files in hits.values())


def test_web_folder_has_the_expected_files() -> None:
    for name in ("index.html", "styles.css", "app.js", "config.js", "js/api.js", "js/admin.js"):
        assert (WEB_DIR / name).is_file(), name


def test_no_markup_or_code_injection_apis_in_web() -> None:
    assert web_source_files()

    assert forbidden_hits(WEB_DIR) == {}


def test_config_js_holds_only_the_default() -> None:
    text = (WEB_DIR / "config.js").read_text(encoding="utf-8")

    assert text.strip() == "export const DEFAULT_API_BASE = null;"


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key in ("src", "href") and value is not None:
                self.urls.append(value)


def test_index_uses_only_relative_local_assets() -> None:
    text = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    parser = _Links()
    parser.feed(text)

    assert {"styles.css", "app.js"} <= set(parser.urls)
    for url in parser.urls:
        assert not url.startswith("/"), url
        assert "://" not in url and not url.startswith("//"), url


def test_web_files_load_nothing_external() -> None:
    """No URL in the served UI files except the CSP's tunnel source (tests/ excluded).

    The Vercel deploy files (vercel.json with its $schema URL, .vercelignore) are
    config, not page code; tests/test_web_deploy.py checks them.
    """
    deploy_files = {"vercel.json", ".vercelignore"}
    files = [p for p in WEB_DIR.rglob("*")
             if p.is_file() and "tests" not in p.parts[-2:-1] and p.name not in deploy_files]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        without_csp = text.replace("https://*.trycloudflare.com", "")
        urls = re.findall(r"(?:https?:)?//[A-Za-z0-9*.-]+\.[A-Za-z]{2,}", without_csp)

        assert urls == [], (path.name, urls)
        assert "@import" not in text, path.name


#: Phase 13 Step B1 monochrome palette (the only colours allowed in styles.css).
PALETTE = {
    "ink": "#111111",
    "charcoal": "#2b2b2b",
    "graphite": "#4a4a48",
    "stone": "#8a8a86",
    "mist": "#d9d9d6",
    "paper": "#f4f3f0",
    "white": "#ffffff",
}
CSS = (WEB_DIR / "styles.css").read_text(encoding="utf-8")


def test_css_uses_only_the_palette() -> None:
    hexes = {h.lower() for h in re.findall(r"#[0-9a-fA-F]{3,8}\b", CSS)}

    assert hexes == set(PALETTE.values())
    for token in ("rgb(", "rgba(", "hsl(", "hsla(", "hwb(", "lab(", "lch(", "oklch(", "color-mix("):
        assert token not in CSS.lower(), token
    named = re.findall(
        r"(?<![\w-])(red|green|blue|orange|yellow|purple|pink|brown|beige|gold|navy|teal|"
        r"gray|grey|black|white|tomato|crimson|salmon)(?![\w-])",
        re.sub(r"/\*.*?\*/|--[\w-]+|var\(--[\w-]+\)", "", CSS, flags=re.DOTALL),
    )
    assert named == []


def test_palette_variables_are_defined_once_in_root() -> None:
    root = re.search(r":root\s*\{([^}]*)\}", CSS)
    assert root is not None
    for name, value in PALETTE.items():
        assert re.search(rf"--{name}:\s*{value}\s*;", root.group(1)), name
    outside = CSS.replace(root.group(0), "")
    assert re.findall(r"#[0-9a-fA-F]{3,8}\b", outside) == []


def _luminance(hex_value: str) -> float:
    def channel(c: int) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_value[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@pytest.mark.parametrize(
    ("text", "background"),
    [
        ("ink", "paper"), ("ink", "white"), ("charcoal", "paper"), ("charcoal", "white"),
        ("graphite", "paper"), ("graphite", "white"), ("white", "ink"), ("white", "charcoal"),
    ],
)
def test_text_pairs_meet_wcag_aa(text: str, background: str) -> None:
    assert contrast(PALETTE[text], PALETTE[background]) >= 4.5


def test_stone_is_never_used_as_a_text_colour_on_light_backgrounds() -> None:
    """Stone is under 4.5:1 on paper and white, so it may only colour non-text details."""
    assert contrast(PALETTE["stone"], PALETTE["paper"]) < 4.5  # why the rule exists
    assert re.findall(r"(?<![\w-])color:\s*var\(--stone\)", CSS) == []


def test_reduced_motion_is_respected() -> None:
    assert "@media (prefers-reduced-motion: reduce)" in CSS


def test_index_has_the_b1_controls() -> None:
    text = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    assert "Enter to send &middot; Shift+Enter for a new line" in text
    assert re.search(r'id="result-region"\s+aria-live="polite"', text)
    assert re.search(r'<button id="mic-button"[^>]*\shidden', text)  # shown only by JS
    assert re.search(r'<p id="voice-note"[^>]*\shidden', text)
    assert "Voice uses your browser's speech service." in text


#: A password-like literal: a quoted value assigned to something named *password*/*secret*,
#: or a hash / header value written into the source.
PASSWORD_LITERALS = [
    re.compile(r"(?i)(password|passwd|secret|pwd)\w*\s*[:=]\s*['\"`][^'\"`\s]{3,}['\"`]"),
    re.compile(r"scrypt\$"),
    re.compile(r"(?i)['\"]X-Admin-Password['\"]\s*:\s*['\"`]"),
]


def test_no_password_like_literal_in_web() -> None:
    files = [p for p in WEB_DIR.rglob("*") if p.is_file()]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pattern in PASSWORD_LITERALS:
            assert pattern.search(text) is None, (path.name, pattern.pattern)


def test_password_scan_catches_samples() -> None:
    samples = [
        "const adminPassword = 'hunter22';",
        'let secretKey = "abcdef";',
        "pwd: `letmein`",
        "RAG_ADMIN_PASSWORD_HASH=scrypt$16384$8$1$x$y",
        'headers: { "X-Admin-Password": "letmein" }',
    ]
    for sample in samples:
        assert any(p.search(sample) for p in PASSWORD_LITERALS), sample
    assert not any(p.search('headers: { "X-Admin-Password": password }') for p in PASSWORD_LITERALS)


def test_password_only_in_a_module_variable() -> None:
    """app.js never writes the password into the DOM, the URL or a message."""
    text = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    assert text.count('"X-Admin-Password": password') == 1  # the one request helper
    assert re.search(r"setAttribute\([^)]*[Pp]assword", text) is None
    assert re.search(r"dataset", text) is None
    assert re.search(r"(textContent|value)\s*=\s*[^;]*\b(adminPassword|candidate)\b", text) is None
    assert re.search(r"location|history\.|URLSearchParams", text.replace("window.location.href", "")) is None
    assert 'adminPasswordInput.value = ""' in text  # cleared after every attempt


def test_index_has_the_admin_controls_hidden_by_default() -> None:
    text = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    for element_id in ("admin-remote-note", "admin-unlock", "admin-panel", "admin-error",
                       "documents-empty", "documents-list"):
        assert re.search(rf'id="{element_id}"[^>]*\shidden', text), element_id
    assert re.search(r'<input id="admin-password" type="password" autocomplete="off"', text)
    assert re.search(r'<input id="upload-file" type="file" accept="\.pdf', text)
    assert re.search(r'<button id="upload-button"[^>]*\sdisabled', text)
    assert "multiple" not in re.search(r"<input id=\"upload-file\"[^>]*>", text).group(0)


def _css_rule(selector: str) -> str:
    """Declarations of the first rule whose selector list is exactly ``selector``."""
    match = re.search(
        r"(?:^|\}|\*/)\s*" + re.escape(selector) + r"\s*\{([^}]*)\}", CSS, re.MULTILINE
    )
    assert match is not None, selector
    return match.group(1)


def test_documents_are_a_list_not_a_layout_table() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    assert "<table" not in html and "<td" not in html
    assert re.search(r'<ul id="documents-list" class="doc-list"[^>]*aria-labelledby="documents-title"', html)
    assert 'createElement("li")' in app
    assert "createElement(\"td\")" not in app and "createElement(\"tr\")" not in app


def test_admin_card_cannot_overflow() -> None:
    """Grid/flex children shrink below their content width; admin rows wrap."""
    assert "min-width: 0" in _css_rule(".layout > *")
    assert re.search(r"\.admin-card,\s*\.admin-card \*\s*\{[^}]*min-width: 0;[^}]*max-width: 100%", CSS)
    admin_bar = _css_rule(".admin-bar")
    assert "flex-wrap: wrap" in admin_bar
    assert "flex-wrap: wrap" in _css_rule(".inline-row")
    assert "flex-wrap: wrap" in _css_rule("#upload-form")
    for selector in (".doc-item", ".doc-head", ".doc-name"):
        assert "min-width: 0" in _css_rule(selector), selector


def test_filenames_wrap_only_at_natural_breaks() -> None:
    assert "overflow-wrap: break-word" in _css_rule(".doc-name")
    assert "overflow-wrap: break-word" in _css_rule(".doc-error")
    admin_css = CSS[CSS.index("/* --- admin panel (Step B2)"):CSS.index("/* --- footer")]
    assert "anywhere" not in admin_css
    assert "flex-shrink: 0" in _css_rule(".doc-head .badge")


def test_js_imports_are_relative() -> None:
    pattern = re.compile(r"""^\s*import\s[^;]*?from\s+["']([^"']+)["']""", re.MULTILINE)
    for path in (WEB_DIR / "app.js", WEB_DIR / "js" / "api.js", WEB_DIR / "js" / "admin.js"):
        for spec in pattern.findall(path.read_text(encoding="utf-8")):
            assert spec.startswith("./") or spec.startswith("../"), (path.name, spec)
