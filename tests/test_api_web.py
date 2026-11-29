"""Phase 13 Step A: the static web UI served at /ui (and GET / -> /ui/).

Through the real app (tmp_path stores, stub model, mocked Ollama). The UI
files are the real ``web/`` folder of the project.
"""

from __future__ import annotations

import asyncio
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
JS_TYPES = ("text/javascript", "application/javascript")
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


def raw_get(app: Any, path: str, raw_path: bytes, host: str = "testserver") -> tuple[int, bytes]:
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


@pytest.mark.parametrize("path", ["/ui/app.js", "/ui/js/api.js", "/ui/config.js"])
def test_scripts_have_a_javascript_content_type(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0].strip() in JS_TYPES


def test_stylesheet_is_css(client: TestClient) -> None:
    response = client.get("/ui/styles.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")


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
    app = make_app(tmp_path)

    assert [m.cls.__name__ for m in app.user_middleware] == [
        "TrustedHostMiddleware",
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
    }
    for index, (name, line) in enumerate(samples.items()):
        (tmp_path / f"f{index}.js").write_text(line, encoding="utf-8")
    (tmp_path / "ok.js").write_text("const eval_seconds = 1; el.textContent = x;", "utf-8")

    hits = forbidden_hits(tmp_path)

    assert set(hits) == set(FORBIDDEN)
    assert all("ok.js" not in files for files in hits.values())


def test_web_folder_has_the_expected_files() -> None:
    for name in ("index.html", "styles.css", "app.js", "config.js", "js/api.js"):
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
    """No URL in the served UI files except the CSP's tunnel source (tests/ excluded)."""
    files = [p for p in WEB_DIR.rglob("*") if p.is_file() and "tests" not in p.parts[-2:-1]]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        without_csp = text.replace("https://*.trycloudflare.com", "")
        urls = re.findall(r"(?:https?:)?//[A-Za-z0-9*.-]+\.[A-Za-z]{2,}", without_csp)

        assert urls == [], (path.name, urls)
        assert "@import" not in text, path.name


def test_js_imports_are_relative() -> None:
    pattern = re.compile(r"""^\s*import\s[^;]*?from\s+["']([^"']+)["']""", re.MULTILINE)
    for path in (WEB_DIR / "app.js", WEB_DIR / "js" / "api.js"):
        for spec in pattern.findall(path.read_text(encoding="utf-8")):
            assert spec.startswith("./") or spec.startswith("../"), (path.name, spec)
