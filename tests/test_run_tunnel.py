"""Tests for scripts/run_tunnel.py (fake process and probe; no network, no cloudflared)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from rag_pipeline.config import PROJECT_ROOT


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "run_tunnel.py"
    spec = importlib.util.spec_from_file_location("run_tunnel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("run_tunnel", module)
    spec.loader.exec_module(module)
    return module


tunnel = _load_script()
Probe = tunnel.Probe
URL = "https://occurs-textile-bottom-retailer.trycloudflare.com"
BANNER = [
    "2026-11-30T02:39:54Z INF Thank you for trying Cloudflare Tunnel.",
    "2026-11-30T02:39:54Z INF Requesting new quick Tunnel on trycloudflare.com...",
    "2026-11-30T02:39:58Z INF +--------------------------------------------------------------+",
    "2026-11-30T02:39:58Z INF |  Your quick Tunnel has been created! Visit it at (it may take |",
    f"2026-11-30T02:39:58Z INF |  {URL}                  |",
    "2026-11-30T02:39:59Z INF Registered tunnel connection connIndex=0 ip=198.41.200.13 location=ams",
]


# --- pure helpers ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (BANNER[4], URL),
        (f"visit {URL}/health now", URL),
        ("https://abc-def.trycloudflare.com", "https://abc-def.trycloudflare.com"),
        ("INF Requesting new quick Tunnel on trycloudflare.com...", None),
        ("ERR failed to request quick Tunnel: Post https://api.trycloudflare.com/tunnel", None),
        ("http://abc-def.trycloudflare.com", None),
        ("https://abc-def.trycloudflare.com.evil.example", None),
        ("https://ABC-DEF.trycloudflare.com", None),
        ("", None),
    ],
)
def test_extract_tunnel_url(line: str, expected: str | None) -> None:
    assert tunnel.extract_tunnel_url(line) == expected


@pytest.mark.parametrize("text", ["1024", "8000", "8001", "65535"])
def test_parse_port_ok(text: str) -> None:
    assert tunnel.parse_port(text) == int(text)


@pytest.mark.parametrize("text", ["80", "1023", "65536", "-1", "+8000", " 8000", "8000.0", "abc", ""])
def test_parse_port_refused(text: str) -> None:
    with pytest.raises(tunnel.UsageError):
        tunnel.parse_port(text)


@pytest.mark.parametrize("url", ["https://example.vercel.app", "https://rag-ui.vercel.app", "https://a.b"])
def test_vercel_url_ok(url: str) -> None:
    assert tunnel.validate_vercel_url(url) == url


@pytest.mark.parametrize(
    "url",
    ["http://example.vercel.app", "https://example.vercel.app/", "https://example.vercel.app/x",
     "https://Example.vercel.app", "https://example.vercel.app:443", "example.vercel.app",
     "https://example.vercel.app?x=1", ""],
)
def test_vercel_url_refused(url: str) -> None:
    with pytest.raises(tunnel.UsageError):
        tunnel.validate_vercel_url(url)


def test_share_link() -> None:
    assert tunnel.build_share_link("https://example.vercel.app", URL) == (
        f"https://example.vercel.app/?api={URL}"
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("connIndex=0 ip=198.41.200.13 location=ams", "connIndex=0 ip=<address> location=ams"),
        ("from 2001:db8::1 at 02:39:54", "from <address> at 02:39:54"),
        ("dial [2606:4700:a0::1]:7844 failed", "dial <address>:7844 failed"),
        ("2026-11-30T02:39:54Z INF ready", "2026-11-30T02:39:54Z INF ready"),
    ],
)
def test_redact_addresses(line: str, expected: str) -> None:
    assert tunnel.redact_addresses(line) == expected


def test_error_lines() -> None:
    assert tunnel.is_error_line("2026-11-30T02:39:54Z ERR failed to connect")
    assert not tunnel.is_error_line(BANNER[0])


@pytest.mark.parametrize(
    ("local", "remote", "decision"),
    [
        (Probe(200, '{"status":"ok"}'), Probe(200, '{"status":"ok"}'), "ok"),
        (Probe(None, error="ConnectError"), Probe(None, error="ConnectError"), "unreachable"),
        (Probe(200, "{}"), Probe(400, "Invalid host header"), "hosts_refused"),
        (Probe(200, "{}"), Probe(404, '{"detail":"Not Found"}'), "unexpected"),
        (Probe(500, "x"), Probe(200, "{}"), "unexpected"),
        (Probe(200, "{}"), Probe(400, "Invalid Content-Length header"), "unexpected"),
    ],
)
def test_precheck_decision(local: Any, remote: Any, decision: str) -> None:
    assert tunnel.precheck_decision(local, remote) == decision


def test_cloudflared_argv() -> None:
    assert tunnel.build_cloudflared_argv("cf.exe", 8001) == [
        "cf.exe", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8001",
    ]


def test_find_cloudflared(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert tunnel.find_cloudflared("C:\\x\\cf.exe") == "C:\\x\\cf.exe"
    monkeypatch.setattr(tunnel, "DEFAULT_CLOUDFLARED", str(tmp_path / "missing.exe"))
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: None)
    assert tunnel.find_cloudflared(None) is None
    present = tmp_path / "cloudflared.exe"
    present.write_bytes(b"")
    monkeypatch.setattr(tunnel, "DEFAULT_CLOUDFLARED", str(present))
    assert tunnel.find_cloudflared(None) == str(present)


# --- run() with a fake process ---------------------------------------------------------------


class FakeProcess:
    """cloudflared stand-in: yields lines, then blocks until stopped (or ends)."""

    def __init__(self, lines: list[str], *, end: bool = False, interrupt_after: bool = False) -> None:
        self._lines = lines
        self._end = end
        self.stopped = threading.Event()
        self.terminated = False
        self.waits: list[float | None] = []
        self.interrupt_after = interrupt_after

    @property
    def stdout(self) -> Iterator[str]:
        for line in self._lines:
            yield line + "\n"
        if not self._end:
            self.stopped.wait(timeout=10)

    def poll(self) -> int | None:
        return 0 if self.stopped.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        self.stopped.set()
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.stopped.set()


def probe_ok(url: str, headers: dict[str, str] | None) -> Any:
    return Probe(200, '{"status":"ok"}')


class Collect:
    def __init__(self, interrupt_on: str | None = None) -> None:
        self.lines: list[str] = []
        self.interrupt_on = interrupt_on

    def __call__(self, text: str) -> None:
        self.lines.append(text)
        if self.interrupt_on is not None and text.startswith(self.interrupt_on):
            self.interrupt_on = None
            raise KeyboardInterrupt


def test_run_prints_url_and_share_link_then_stops_on_ctrl_c() -> None:
    process = FakeProcess(BANNER)
    argv_seen: list[list[str]] = []
    out = Collect(interrupt_on="The tunnel may need")  # simulate Ctrl+C after the link

    def popen(argv: list[str]) -> Any:
        argv_seen.append(argv)
        return process

    code = tunnel.run(8001, "https://example.vercel.app", "cf.exe", popen=popen,
                      probe=probe_ok, out=out)

    assert code == 0
    assert argv_seen == [tunnel.build_cloudflared_argv("cf.exe", 8001)]
    assert f"Tunnel URL: {URL}" in out.lines
    assert f"Share this link: https://example.vercel.app/?api={URL}" in out.lines
    assert out.lines[-1] == "Tunnel stopped."
    assert process.waits  # waited for cloudflared to stop
    text = "\n".join(out.lines)
    assert "198.41" not in text and "Registered tunnel" not in text  # nothing else echoed


def test_run_without_vercel_url_prints_a_hint() -> None:
    out = Collect(interrupt_on="The tunnel may need")
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: FakeProcess(BANNER),
                      probe=probe_ok, out=out)

    assert code == 0
    assert f"Tunnel URL: {URL}" in out.lines
    assert not any(line.startswith("Share this link") for line in out.lines)
    assert any(line.startswith("Hint: pass --vercel-url") for line in out.lines)


def test_run_echoes_error_lines_redacted() -> None:
    lines = ["2026-11-30T02:39:54Z ERR dial tcp 198.41.200.13:7844: i/o timeout", *BANNER]
    out = Collect(interrupt_on="The tunnel may need")

    tunnel.run(8000, None, "cf.exe", popen=lambda argv: FakeProcess(lines), probe=probe_ok, out=out)

    assert "cloudflared: 2026-11-30T02:39:54Z ERR dial tcp <address>:7844: i/o timeout" in out.lines


def test_run_times_out_without_url() -> None:
    process = FakeProcess(BANNER[:2])
    now = [0.0]

    def clock() -> float:
        now[0] += 5.0
        return now[0]

    out = Collect()
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: process, probe=probe_ok,
                      out=out, url_timeout=60.0, clock=clock)

    assert code == 1
    assert out.lines[-1] == "ERROR: cloudflared printed no tunnel URL within 60 s."
    assert process.waits


def test_run_cloudflared_ends_before_url() -> None:
    out = Collect()
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: FakeProcess(BANNER[:2], end=True),
                      probe=probe_ok, out=out)

    assert code == 1
    assert out.lines[-1] == "ERROR: cloudflared ended before printing a tunnel URL."


def test_run_cloudflared_ends_after_url() -> None:
    out = Collect()
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: FakeProcess(BANNER, end=True),
                      probe=probe_ok, out=out)

    assert code == 1
    assert out.lines[-1] == "ERROR: cloudflared stopped by itself."


def test_run_refuses_when_api_unreachable() -> None:
    started: list[Any] = []
    out = Collect()
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: started.append(argv),
                      probe=lambda url, headers: Probe(None, error="ConnectError"), out=out)

    assert code == 1 and started == []
    assert "no API answers" in out.lines[0]


def test_run_refuses_when_hosts_refuse_the_tunnel() -> None:
    seen: list[tuple[str, Any]] = []

    def probe(url: str, headers: dict[str, str] | None) -> Any:
        seen.append((url, headers))
        return Probe(400, "Invalid host header") if headers else Probe(200, "{}")

    started: list[Any] = []
    out = Collect()
    code = tunnel.run(8001, None, "cf.exe", popen=lambda argv: started.append(argv),
                      probe=probe, out=out)

    assert code == 2 and started == []
    assert seen == [
        ("http://127.0.0.1:8001/health", None),
        ("http://127.0.0.1:8001/health", {"Host": tunnel.PROBE_HOST, "CF-Ray": "precheck"}),
    ]
    assert f"  {tunnel.PUBLIC_HOSTS_LINE}" in out.lines


def test_run_terminates_if_cloudflared_does_not_stop() -> None:
    class Stubborn(FakeProcess):
        def wait(self, timeout: float | None = None) -> int:
            self.waits.append(timeout)
            if not self.terminated:
                raise subprocess.TimeoutExpired("cloudflared", timeout or 0)
            return 1

    process = Stubborn(BANNER)
    code = tunnel.run(8000, None, "cf.exe", popen=lambda argv: process, probe=probe_ok,
                      out=Collect(interrupt_on="The tunnel may need"))

    assert code == 0 and process.terminated


# --- main(): argument validation --------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [["--port", "80"], ["--port", "abc"], ["--vercel-url", "http://x.vercel.app"],
     ["--vercel-url", "https://x.vercel.app/"]],
)
def test_main_invalid_arguments_exit_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert tunnel.main(argv, popen=lambda a: pytest.fail("started"), probe=probe_ok) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_main_missing_cloudflared_exit_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tunnel, "DEFAULT_CLOUDFLARED", str(tmp_path / "none.exe"))
    monkeypatch.setattr(tunnel.shutil, "which", lambda name: None)

    assert tunnel.main([], popen=lambda a: pytest.fail("started"), probe=probe_ok) == 1
    assert "cloudflared not found" in capsys.readouterr().err


def test_main_passes_port_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(port: int, vercel_url: str | None, cloudflared: str, **kwargs: Any) -> int:
        seen.update(port=port, vercel_url=vercel_url, cloudflared=cloudflared)
        return 0

    monkeypatch.setattr(tunnel, "run", fake_run)
    assert tunnel.main(["--port", "8001", "--vercel-url", "https://example.vercel.app",
                        "--cloudflared", "cf.exe"]) == 0
    assert seen == {"port": 8001, "vercel_url": "https://example.vercel.app", "cloudflared": "cf.exe"}


def test_default_port_is_8000(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(tunnel, "run", lambda port, *a, **k: seen.setdefault("port", port) and 0)
    tunnel.main(["--cloudflared", "cf.exe"])
    assert seen["port"] == 8000


def test_script_writes_no_files_and_never_prints_raw_output() -> None:
    source = (PROJECT_ROOT / "scripts" / "run_tunnel.py").read_text(encoding="utf-8")
    import re

    assert re.search(r"(?<![\w.])open\(|\.open\(|write_text|write_bytes", source) is None
    # The only places that print cloudflared lines go through redact_addresses.
    assert source.count('out("cloudflared: " + redact_addresses(line))') == 2
