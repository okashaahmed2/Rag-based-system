# Public mode (Phase 13 Step D)

Public mode = the live API on this PC answers questions from the Vercel page
through a Cloudflare quick tunnel. The PC must be on, and the API and the
tunnel must be running. Only `POST /query` and `GET /health` (status only)
are reachable over the tunnel; every other path answers 404 (the exposure
gate, `src/rag_pipeline/api/exposure.py`). Admin (upload, documents, jobs)
keeps working only on this PC.

## 1. `.env` (once, by you; never committed)

Add or change these two lines (see `.env.example`):

```
RAG_API_ALLOWED_HOSTS=["127.0.0.1","localhost","*.trycloudflare.com"]
RAG_API_CORS_ORIGINS=["https://<your-project>.vercel.app"]
```

- `*.trycloudflare.com` admits EVERY quick tunnel's host, not only yours.
  That is safe only because the exposure gate still applies: a request
  through any tunnel is remote and reaches only `/query` and `/health`.
- The CORS origin is the exact address of your Vercel page (https, lower
  case, no trailing slash).

## 2. Start the live API in public mode (terminal 1)

Normal (today):

```powershell
.venv\Scripts\python.exe -m uvicorn rag_pipeline.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Public mode (the same plus `--no-proxy-headers`):

```powershell
.venv\Scripts\python.exe -m uvicorn rag_pipeline.api.app:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

Why `--no-proxy-headers`: uvicorn trusts `X-Forwarded-For` from 127.0.0.1 by
default, and cloudflared connects from 127.0.0.1, so the console access log
would show each visitor's address (seen in Step C2). With the flag the access
log shows 127.0.0.1 for every request (verified in Step D1 on staging: 7
access lines, 0 other addresses). The exposure gate does not use the client
address at all, so nothing else changes.

## 3. Start the tunnel and get the share link (terminal 2)

```powershell
.venv\Scripts\python.exe scripts\run_tunnel.py --vercel-url https://<your-project>.vercel.app
```

The script checks that the API answers and accepts tunnel hosts (if not, it
prints the `.env` line to add and stops), starts cloudflared
(`C:\Program Files (x86)\cloudflared\cloudflared.exe`, or `--cloudflared
<path>`), and prints:

```
Tunnel URL: https://<four-words>.trycloudflare.com
Share this link: https://<your-project>.vercel.app/?api=https://<four-words>.trycloudflare.com
```

Share the second line. The tunnel host changes every time the tunnel
restarts, so a new link is needed after every restart. cloudflared's own
log lines (which contain addresses) are never printed or saved.

## 4. Stop

Ctrl+C in terminal 2 (tunnel; exit 0), then Ctrl+C in terminal 1 (API).

## n8n keeps working

n8n calls `http://127.0.0.1:8000` without any proxy header, so the gate
treats it as local: `/ingest/scan` and `/status` work as before, in normal
and in public mode.

## Not covered here

- The Vercel deploy itself (Step D2: you sign up / import the repo with Root
  Directory = `web`, framework preset "Other", no build command).
- Cloudflare's own response timeout vs the 120 s LLM timeout (a 524 is
  expected for very slow answers; not tested).
- The local-browser CSRF on `POST /ingest/scan` (open item).
