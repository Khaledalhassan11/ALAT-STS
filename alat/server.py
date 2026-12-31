"""The one process: call page, widget, dashboard and realtime socket.

    python run_alat.py            # http://127.0.0.1:7870/

Two doors, kept apart on purpose. The call page may be opened to the public
(PUBLIC_CALLS, for the widget on alat.com); the dashboard holds recordings of
visitors, so it never is.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.requests import HTTPConnection

from alat import agent, config, knowledge, providers, recording
from alat.realtime import RealtimeSession
from alat.vad import ensure_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s")
# httpx logs every request at INFO, one line per turn and provider.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("alat.server")

DIST = config.REPO_ROOT / "web" / "dist"


async def _warm_speech() -> None:
    """Synthesise a throwaway phrase, so the greeting is not the slow first
    call to a cold synthesiser. Runs in the background: a failed warm-up is
    reported on the page and never delays boot."""
    if not config.WITTIFY_TTS_API_KEY:
        return
    started = time.perf_counter()
    try:
        await providers.synthesize("أهلاً وسهلاً", config.TTS_VOICE)
    except Exception as exc:  # noqa: BLE001 - a cold synthesiser is not a failure
        logger.warning("Could not warm the synthesiser: %r", exc)
        return
    logger.info("Synthesiser warm in %.0f ms", (time.perf_counter() - started) * 1000)


def missing_keys() -> list[str]:
    """The credentials without which a call cannot work, by variable name."""
    missing = [] if config.llm_routes() else ["GROQ_API_KEY"]
    name, value = config.stt_key()
    if not value and name not in missing:
        missing.append(name)
    if not (config.WITTIFY_BROWSER_API_KEY if config.voice_by_browser() else config.WITTIFY_TTS_API_KEY):
        missing.append("WITTIFY_TTS_API_KEY")
    return missing


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pay the loading costs at boot, and fail here rather than mid-call if
    # the facts or the links cannot be read.
    ensure_model()
    prompt = agent.build_system_prompt(voice=config.TTS_VOICE, language=config.DEFAULT_LANGUAGE)
    logger.info("Knowledge: %d pages to show, prompt of %d characters", len(knowledge.links()), len(prompt))
    logger.info(
        "STT=%s  LLM=%s  TTS=%s (%s)",
        config.stt_model(),
        " > ".join(f"{r.name}:{r.model}" for r in config.llm_routes()) or "none",
        config.TTS_MODEL,
        config.TTS_VOICE,
    )
    for name in missing_keys():
        logger.warning("%s is not set: calls will not work until it is.", name)
    if not config.voice_named(config.TTS_VOICE_SETTING):
        logger.warning(
            "TTS_VOICE=%s is not a voice; using %s. The voices are: %s",
            config.TTS_VOICE_SETTING, config.TTS_VOICE, ", ".join(config.TTS_VOICES),
        )
    if not config.APP_PASSCODE:
        logger.warning("APP_PASSCODE is not set: the dashboard answers only on this computer.")
    tasks = []
    if config.voice_by_browser():
        logger.info("Voice: each signed-in caller's browser connects to Wittify itself.")
        if config.PUBLIC_CALLS:
            logger.warning(
                "PUBLIC_CALLS: visitors who have not signed in are not given the key, "
                "and hear a voice only if Wittify also answers this server."
            )
    else:
        if config.WITTIFY_VIA != "server":
            logger.error(
                "WITTIFY_VIA=%s is not in use, and this server connects to Wittify instead: %s.",
                config.WITTIFY_VIA,
                "set APP_PASSCODE first, or anyone could take the key"
                if config.WITTIFY_VIA == "browser" else "it is either server or browser",
            )
        tasks.append(asyncio.create_task(_warm_speech()))
        if config.WITTIFY_TTS_API_KEY:
            tasks.append(asyncio.create_task(providers.wittify.keep_connected()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await providers.aclose()


app = FastAPI(title="Alat voice assistant", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

# ── Passcode ─────────────────────────────────────────────────────────────
# The cookie carries its own expiry and an HMAC over it, keyed by the
# passcode: nothing to store, and changing the passcode ends every session.

SESSION_COOKIE = "alat_session"


def _sign(expiry: str) -> str:
    return hmac.new(config.APP_PASSCODE.encode(), expiry.encode(), hashlib.sha256).hexdigest()


def _issue_token() -> str:
    expiry = str(int(time.time()) + config.APP_SESSION_TTL_S)
    return f"{expiry}.{_sign(expiry)}"


def _token_valid(token: str) -> bool:
    expiry, _, signature = (token or "").rpartition(".")
    if not config.APP_PASSCODE or not hmac.compare_digest(signature.encode(), _sign(expiry).encode()):
        return False
    return expiry.isdigit() and int(expiry) > time.time()


def _signed_in(conn: HTTPConnection) -> bool:
    return _token_valid(conn.cookies.get(SESSION_COOKIE, ""))


def _on_this_computer(conn: HTTPConnection) -> bool:
    """A direct connection from loopback. A proxied one is not: behind a
    hosting platform every visitor arrives from a local-looking address."""
    if conn.headers.get("x-forwarded-for") or conn.headers.get("forwarded") or conn.client is None:
        return False
    try:
        return ipaddress.ip_address(conn.client.host).is_loopback
    except ValueError:
        return False


def may_call(conn: HTTPConnection) -> bool:
    return config.PUBLIC_CALLS or not config.APP_PASSCODE or _signed_in(conn)


def may_review(conn: HTTPConnection) -> bool:
    return _signed_in(conn) if config.APP_PASSCODE else _on_this_computer(conn)


# What needs the reviewer's door. Everything else needs only the caller's.
_REVIEW_PATHS = ("/dashboard", "/api/dashboard")
# Reachable by anyone, or there would be no way in (and no health check).
_OPEN_PATHS = {"/api/login", "/healthz", "/favicon.ico", "/widget.js"}

LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alat voice assistant</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; display:grid; place-items:center;
         font:16px/1.6 "IBM Plex Sans Arabic",system-ui,"Segoe UI",sans-serif; background:#031b27; color:#f4f8fa; }
  form { width:min(92vw,360px); }
  h1 { margin:0 0 24px; font-size:22px; font-weight:600; line-height:1.4; }
  h1 span { display:block; }
  label { display:block; margin-bottom:8px; font-size:14px; color:#a9c0cb; }
  input { width:100%; padding:12px 14px; border-radius:4px; font:inherit;
          border:1px solid #2b5063; background:#05283a; color:inherit; }
  input:focus { outline:2px solid #09dac5; outline-offset:1px; }
  button { width:100%; margin-top:16px; padding:12px; border:0; border-radius:4px;
           background:#09dac5; color:#031b27; font:inherit; font-weight:600; cursor:pointer; }
  p { margin:16px 0 0; color:#ff9f9f; font-size:14px; }
</style></head><body>
<form id="f">
  <h1><span>Alat voice assistant</span><span lang="ar" dir="rtl" style="text-align:left">مساعد آلات الصوتي</span></h1>
  <label for="p">Passcode</label>
  <input id="p" type="password" autocomplete="current-password" required autofocus>
  <button type="submit">Continue</button>
  <p id="e" role="alert" hidden></p>
</form>
<script>
  const e = document.getElementById("e");
  document.getElementById("f").addEventListener("submit", async (ev) => {
    ev.preventDefault(); e.hidden = true;
    try {
      const r = await fetch("/api/login", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passcode: document.getElementById("p").value }) });
      if (r.ok) { location.reload(); return; }
      e.textContent = "That passcode is not right.";
    } catch { e.textContent = "The server cannot be reached."; }
    e.hidden = false;
  });
</script></body></html>"""

LOCAL_ONLY_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Dashboard closed</title>
<body style="font:16px/1.7 system-ui;margin:4rem auto;max-width:38rem;padding:0 1.5rem;background:#031b27;color:#f4f8fa">
<h1 style="font-size:1.3rem">The dashboard is closed to other computers</h1>
<p>It holds recordings of visitors. Set APP_PASSCODE in .env and restart to open it with a passcode.</p></body></html>"""


@app.middleware("http")
async def gate(request: Request, call_next):
    path = request.url.path
    review = path.startswith(_REVIEW_PATHS)
    allowed = path in _OPEN_PATHS or (may_review(request) if review else may_call(request))
    if allowed:
        response = await call_next(request)
    elif path.startswith("/api/"):
        response = JSONResponse({"error": "passcode required"}, status_code=401)
    elif not config.APP_PASSCODE:
        response = HTMLResponse(LOCAL_ONLY_PAGE, status_code=403)
    else:
        response = HTMLResponse(LOGIN_PAGE, status_code=401)
    # Only the call page may be framed, and only by the sites named for it.
    frames = " ".join(("'self'", *config.EMBED_ORIGINS)) if not review else "'none'"
    response.headers["Content-Security-Policy"] = f"frame-ancestors {frames}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.post("/api/login")
async def login(request: Request) -> Response:
    try:
        supplied = str((await request.json()).get("passcode", ""))
    except Exception:  # noqa: BLE001 - an empty or malformed body is just a miss
        supplied = ""
    if not config.APP_PASSCODE or not hmac.compare_digest(supplied.encode(), config.APP_PASSCODE.encode()):
        await asyncio.sleep(0.5)  # Makes guessing slow without locking anyone out.
        return JSONResponse({"error": "incorrect passcode"}, status_code=401)
    response = JSONResponse({"ok": True})
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        SESSION_COOKIE, _issue_token(), max_age=config.APP_SESSION_TTL_S,
        httponly=True, samesite="lax", secure=secure, path="/",
    )
    return response


@app.post("/api/logout")
async def logout() -> Response:
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


# ── The call page ────────────────────────────────────────────────────────


@app.get("/api/config")
async def page_config(request: Request) -> dict:
    """What the page needs before a call: the voices, and why one might fail."""
    return {
        "voices": [
            {"id": voice, "ar": ar, "en": en, "gender": gender}
            for voice, (ar, en, gender) in config.PERSONAS.items()
        ],
        "default_voice": config.TTS_VOICE,
        "default_language": config.DEFAULT_LANGUAGE,
        "recording": config.RECORDING_ENABLED,
        "signed_in": bool(config.APP_PASSCODE) and _signed_in(request),
        "can_review": may_review(request),
        "missing_keys": missing_keys(),
        "speech_error": providers.last_tts_error,
    }


_live_calls: set[int] = set()


def _same_origin(websocket: WebSocket) -> bool:
    """A browser names the page it dials from; only our own page may. A caller
    with no Origin is not a browser and carries nobody's cookies."""
    origin = websocket.headers.get("origin")
    return not origin or urlsplit(origin).netloc == websocket.headers.get("host")


@app.websocket("/v1/realtime")
async def realtime(websocket: WebSocket) -> None:
    if not _same_origin(websocket) or not may_call(websocket):
        await websocket.close(code=4401, reason="not allowed")
        return
    await websocket.accept()
    if len(_live_calls) >= config.MAX_CONCURRENT_CALLS:
        await websocket.close(code=4429, reason="busy")
        return
    _live_calls.add(id(websocket))
    try:
        # The key goes to the page only behind the passcode, public calls or not.
        by_browser = config.voice_by_browser() and _signed_in(websocket)
        await RealtimeSession(
            websocket, resume=websocket.query_params.get("resume", ""), by_browser=by_browser
        ).run()
    finally:
        _live_calls.discard(id(websocket))


@app.get("/healthz")
async def healthz() -> JSONResponse:
    ready = (DIST / "index.html").is_file()
    return JSONResponse(
        {
            "status": "ok" if ready else "degraded",
            "ui": "built" if ready else "missing",
            "voice": "browser" if config.voice_by_browser() else "server",
            "calls": len(_live_calls),
        },
        status_code=200 if ready else 503,
    )


# ── The dashboard ────────────────────────────────────────────────────────


@app.get("/api/dashboard/calls")
def dashboard_calls() -> dict:
    return {"calls": recording.records()}


@app.get("/api/dashboard/calls/{call_id}/audio")
def dashboard_audio(call_id: str) -> FileResponse:
    """One recording. The id is checked against the folder's own listing rather
    than joined into a path, so a crafted id cannot escape it."""
    directory = Path(config.RECORDINGS_DIR)
    known = {path.stem: path for path in directory.glob("*.wav")} if directory.is_dir() else {}
    if call_id not in known:
        raise HTTPException(status_code=404, detail="No such recording.")
    return FileResponse(known[call_id], media_type="audio/wav")


# ── The built front-end ──────────────────────────────────────────────────

BUILD_HINT = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Build the page</title>
<body style="font:16px/1.7 system-ui;margin:3rem auto;max-width:42rem;padding:0 1.5rem;background:#031b27;color:#f4f8fa">
<h1 style="font-size:1.25rem">The page has not been built yet</h1><p>Build it once, then reload:</p>
<pre style="background:#05283a;padding:1rem;border-radius:4px">cd web
npm install
npm run build</pre></body></html>"""


def _page(name: str) -> HTMLResponse:
    """A built HTML shell. Never cached: it names the current hashed files."""
    try:
        html = (DIST / name).read_text(encoding="utf-8")
    except OSError:
        return HTMLResponse(BUILD_HINT, status_code=503)
    return HTMLResponse(html, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/")
async def index() -> HTMLResponse:
    return _page("index.html")


@app.get("/dashboard")
async def dashboard() -> HTMLResponse:
    return _page("dashboard.html")


# Last, so every route above wins. The folder is made if the page has not been
# built yet, which `_page` explains better than a crash at import.
DIST.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=DIST), name="static")
