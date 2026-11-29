"""Start a Cloudflare quick tunnel to the local API and print the share link.

Steps (Phase 13 Step D1):

1. Validate ``--port`` (plain integer 1024-65535, default 8000) and
   ``--vercel-url`` (``https://<lower-case host>``, optional); bad values exit 2.
2. Pre-check the running API: ``GET http://127.0.0.1:<port>/health`` must answer
   (else exit 1), and the same request with a ``*.trycloudflare.com`` Host and a
   ``CF-Ray`` header must not be refused by TrustedHost (400 "Invalid host
   header" -> print what to add to .env, exit 2).
3. Start ``cloudflared tunnel --no-autoupdate --url http://127.0.0.1:<port>``
   and read its output until a ``https://<words>.trycloudflare.com`` URL
   appears (60 s, else exit 1).
4. Print the tunnel URL and, with ``--vercel-url``, ``Share this link:
   <vercel_url>/?api=<tunnel_url>``.
5. Keep running until Ctrl+C (or Ctrl+Break): cloudflared gets the same
   console signal and stops; exit 0.

Privacy: cloudflared's own output is kept in memory only and never echoed,
except the URL and error lines, and every printed line has IP addresses
masked. Nothing is written to a file.

Usage (PowerShell, from the project root)::

    .venv\\Scripts\\python.exe scripts\\run_tunnel.py --vercel-url https://<project>.vercel.app
    .venv\\Scripts\\python.exe scripts\\run_tunnel.py --port 8001 --vercel-url https://example.vercel.app

Exit codes: 0 stopped by Ctrl+C; 1 API not reachable, cloudflared missing,
no URL within 60 s or cloudflared ended by itself; 2 invalid arguments or the
API's allowed hosts refuse the tunnel host.
"""

from __future__ import annotations

import argparse
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

DEFAULT_CLOUDFLARED = r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
DEFAULT_PORT = 8000
MIN_PORT, MAX_PORT = 1024, 65535
URL_TIMEOUT_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 15.0
#: Lines of cloudflared output kept in memory (never written anywhere).
KEPT_LINES = 500

EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2

_PORT_DIGITS = re.compile(r"^[0-9]{1,5}$")
_VERCEL_URL = re.compile(r"^https://[a-z0-9.-]+$")
#: A quick-tunnel URL: hyphenated words (so "https://api.trycloudflare.com" never matches).
_TUNNEL_URL = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com(?![\w.-])")
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
#: IPv6: "::" somewhere, or at least three colons (so "02:39:54" timestamps stay readable).
_IPV6 = re.compile(
    r"\[?(?:[0-9a-fA-F]{0,4}:){3,7}[0-9a-fA-F]{0,4}\]?|\[?[0-9a-fA-F:]*::[0-9a-fA-F:]*\]?"
)
#: Probe Host used by the pre-check (any *.trycloudflare.com name works for TrustedHost).
PROBE_HOST = "precheck-probe.trycloudflare.com"
PUBLIC_HOSTS_LINE = 'RAG_API_ALLOWED_HOSTS=["127.0.0.1","localhost","*.trycloudflare.com"]'


class UsageError(ValueError):
    """An invalid command-line value (exit 2)."""


def parse_port(value: str) -> int:
    """Plain digits in 1024-65535, as ``run_api_staging.py serve --port``."""
    if not isinstance(value, str) or _PORT_DIGITS.fullmatch(value) is None:
        raise UsageError("--port must be a plain integer between 1024 and 65535")
    port = int(value)
    if not MIN_PORT <= port <= MAX_PORT:
        raise UsageError(f"--port must be between {MIN_PORT} and {MAX_PORT}, got {port}")
    return port


def validate_vercel_url(value: str) -> str:
    """``https://<lower-case host>`` only (no path, port, query or trailing slash)."""
    if not isinstance(value, str) or _VERCEL_URL.fullmatch(value) is None:
        raise UsageError(
            "--vercel-url must look like https://<project>.vercel.app "
            "(https, lower case, no path, no trailing slash)"
        )
    return value


def extract_tunnel_url(line: str) -> str | None:
    """The quick-tunnel URL in one cloudflared output line, or None."""
    match = _TUNNEL_URL.search(line) if isinstance(line, str) else None
    return match.group(0) if match else None


def build_share_link(vercel_url: str, tunnel_url: str) -> str:
    """``<vercel_url>/?api=<tunnel_url>`` (the UI's resolveApiBase reads ?api=)."""
    return f"{vercel_url}/?api={tunnel_url}"


def redact_addresses(line: str) -> str:
    """Mask IPv4 / IPv6 addresses in a line before it is printed."""
    return _IPV6.sub("<address>", _IPV4.sub("<address>", line))


def is_error_line(line: str) -> bool:
    """cloudflared error lines (zerolog console format: "... ERR ...")."""
    return bool(re.search(r"\b(ERR|FTL|ERROR|FATAL)\b", line))


@dataclass(frozen=True)
class Probe:
    """Result of one HTTP probe: status code and body text, or a transport error."""

    status: int | None
    text: str = ""
    error: str | None = None


def precheck_decision(local: Probe, tunnel_host: Probe) -> str:
    """Decide from the two /health probes: "ok", "unreachable", "hosts_refused" or "unexpected".

    ``local`` is a plain request to 127.0.0.1; ``tunnel_host`` carries a
    ``*.trycloudflare.com`` Host + CF-Ray (what a tunnel request looks like).
    """
    if local.status is None:
        return "unreachable"
    if tunnel_host.status == 400 and "Invalid host header" in tunnel_host.text:
        return "hosts_refused"
    if local.status == 200 and tunnel_host.status == 200:
        return "ok"
    return "unexpected"


def http_probe(url: str, headers: dict[str, str] | None = None) -> Probe:
    """GET ``url`` once (10 s); a connection problem becomes Probe(status=None)."""
    try:
        response = httpx.get(url, headers=headers or {}, timeout=10.0)
    except httpx.HTTPError as exc:
        return Probe(status=None, error=type(exc).__name__)
    return Probe(status=response.status_code, text=response.text[:200])


def find_cloudflared(option: str | None) -> str | None:
    """--cloudflared if given, else the default full path if it exists, else PATH."""
    if option:
        return option
    if Path(DEFAULT_CLOUDFLARED).is_file():
        return DEFAULT_CLOUDFLARED
    return shutil.which("cloudflared")


def build_cloudflared_argv(cloudflared: str, port: int) -> list[str]:
    return [cloudflared, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]


class TunnelProcess(Protocol):
    stdout: Iterable[str] | None

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def terminate(self) -> None: ...


Popen = Callable[[list[str]], TunnelProcess]
Out = Callable[[str], None]


def default_popen(argv: list[str]) -> TunnelProcess:
    # Same console (no new process group): Ctrl+C / Ctrl+Break reach cloudflared too.
    return subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1,
    )


def _reader(process: TunnelProcess, lines: queue.Queue[str | None], kept: deque[str]) -> None:
    for line in process.stdout or ():
        kept.append(line.rstrip("\n"))
        lines.put(line.rstrip("\n"))
    lines.put(None)  # end of output


def _out(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _install_break_handler() -> None:
    """Ctrl+Break behaves like Ctrl+C (KeyboardInterrupt) on Windows."""
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signal.signal(sigbreak, signal.default_int_handler)


def run(
    port: int,
    vercel_url: str | None,
    cloudflared: str,
    *,
    popen: Popen = default_popen,
    probe: Callable[[str, dict[str, str] | None], Probe] = http_probe,
    out: Out = _out,
    url_timeout: float = URL_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Pre-check, start the tunnel, print the link and wait; return the exit code."""
    health = f"http://127.0.0.1:{port}/health"
    decision = precheck_decision(
        probe(health, None),
        probe(health, {"Host": PROBE_HOST, "CF-Ray": "precheck"}),
    )
    if decision == "unreachable":
        out(f"ERROR: no API answers on http://127.0.0.1:{port}/health; start it first.")
        return EXIT_ERROR
    if decision == "hosts_refused":
        out("ERROR: the running API refuses tunnel hosts (400 Invalid host header).")
        out("Add this line to .env, restart the API, then run this script again:")
        out(f"  {PUBLIC_HOSTS_LINE}")
        return EXIT_USAGE
    if decision != "ok":
        out(f"WARNING: unexpected /health answers during the pre-check ({decision}); continuing.")

    process = popen(build_cloudflared_argv(cloudflared, port))
    lines: queue.Queue[str | None] = queue.Queue()
    kept: deque[str] = deque(maxlen=KEPT_LINES)
    threading.Thread(target=_reader, args=(process, lines, kept), daemon=True).start()

    try:
        tunnel_url = None
        deadline = clock() + url_timeout
        while tunnel_url is None:
            remaining = deadline - clock()
            if remaining <= 0:
                out(f"ERROR: cloudflared printed no tunnel URL within {url_timeout:.0f} s.")
                _stop(process)
                return EXIT_ERROR
            try:
                line = lines.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if line is None:
                out("ERROR: cloudflared ended before printing a tunnel URL.")
                return EXIT_ERROR
            if is_error_line(line):
                out("cloudflared: " + redact_addresses(line))
            tunnel_url = extract_tunnel_url(line)

        out(f"Tunnel URL: {tunnel_url}")
        if vercel_url:
            out(f"Share this link: {build_share_link(vercel_url, tunnel_url)}")
        else:
            out("Hint: pass --vercel-url https://<project>.vercel.app to print the share link.")
        out("The tunnel may need 10-30 s before it answers. Ctrl+C stops it.")

        while True:
            line = lines.get()
            if line is None:
                out("ERROR: cloudflared stopped by itself.")
                return EXIT_ERROR
            if is_error_line(line):
                out("cloudflared: " + redact_addresses(line))
    except KeyboardInterrupt:
        out("Stopping the tunnel...")
        _stop(process)
        out("Tunnel stopped.")
        return EXIT_OK


def _stop(process: TunnelProcess) -> None:
    """cloudflared already got the console Ctrl+C; wait, then terminate if needed."""
    try:
        process.wait(timeout=STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=STOP_TIMEOUT_SECONDS)
    except KeyboardInterrupt:  # a second Ctrl+C while waiting
        process.terminate()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", default=str(DEFAULT_PORT),
                        help=f"local API port (default {DEFAULT_PORT}; {MIN_PORT}-{MAX_PORT})")
    parser.add_argument("--vercel-url", default=None,
                        help="the deployed UI, e.g. https://<project>.vercel.app")
    parser.add_argument("--cloudflared", default=None,
                        help=f"cloudflared executable (default: {DEFAULT_CLOUDFLARED}, else PATH)")
    return parser


def main(argv: Sequence[str] | None = None, **run_kwargs: Any) -> int:
    args = build_parser().parse_args(argv)
    try:
        port = parse_port(args.port)
        vercel_url = None if args.vercel_url is None else validate_vercel_url(args.vercel_url)
    except UsageError as exc:
        sys.stderr.write(f"REFUSED: {exc}\n")
        return EXIT_USAGE
    cloudflared = find_cloudflared(args.cloudflared)
    if cloudflared is None:
        sys.stderr.write(f"ERROR: cloudflared not found ({DEFAULT_CLOUDFLARED} or PATH)\n")
        return EXIT_ERROR
    return run(port, vercel_url, cloudflared, **run_kwargs)


if __name__ == "__main__":
    _install_break_handler()
    sys.exit(main())
