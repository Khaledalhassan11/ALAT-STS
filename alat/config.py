"""Central configuration for Alat's website voice assistant.

Every secret comes from the environment (see `.env.example`); nothing is
hardcoded here. `load_dotenv()` is called once at import so the CLI
entrypoints and the server pick up the same values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no dependency on python-dotenv).

    Existing environment variables win, so `FOO=x python -m ...` still
    overrides the file.
    """
    env_path = path or REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_dotenv()


def _env(name: str, default: str = "") -> str:
    """An environment value, or `default` when it is unset *or blank*.

    A `.env` copied from the example with a value left empty ("TTS_VOICE=")
    should mean "use the default", not "use the empty string".
    """
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


# ── Credentials ──────────────────────────────────────────────────────────
GROQ_API_KEY = _env("GROQ_API_KEY")
NABEH_API_KEY = _env("NABEH_API_KEY")
WITTIFY_TTS_API_KEY = _env("WITTIFY_TTS_API_KEY")
WITTIFY_ASR_API_KEY = _env("WITTIFY_ASR_API_KEY")

# ── Speech-to-text ───────────────────────────────────────────────────────
# The recognisers to try, best first, separated by commas. The next one is used
# when one fails, stalls or gets stuck; one without a key is left out.
#   nabeh   -> cohere-asr-arabic
#   wittify -> Wittify ASR (Faheem), which corrects its own transcript
#   groq    -> whisper-large-v3-turbo
# Or "auto": Nabeh and Groq listen to every utterance together, and Groq's words
# are used for English sentences, Nabeh's for everything else.
#
# Measured on 29 December 2026 on 36 clips of synthetic voices asking visitors'
# questions. Word errors, clean / with other voices in the background:
#              Arabic       English
#   nabeh      6% /  6%     4% / 75%
#   wittify    6% /  8%     6% / 73%
#   groq      10% / 39%     2% /  2%
#   auto       6% /  6%     2% /  2%
# On short, clean questions ("Who runs it?", "مين رئيسه؟", 64 clips, four voices)
# the gap is wider. Right language, Arabic / English of 32 each: the order above
# 32 / 18, auto 31 / 32. Nabeh writes Arabic for "How big is it?".
# Groq also takes one-word Arabic answers for English ("لا" -> "Look").
# On 30 December 2026, 48 questions in 11 voices, cut out by the detector as in a
# real call. Words right, Arabic / English: the order above 90% / 82%, auto 90% / 95%.
# (With the detector dropping the first syllable, as it used to: 84% / 8%.)
DEFAULT_STT_PROVIDER = "nabeh,wittify,groq"
STT_PROVIDER = _env("STT_PROVIDER", DEFAULT_STT_PROVIDER).lower()
NABEH_STT_URL = _env("NABEH_STT_URL", "https://brain-api.nabeh.app/v1/audio/transcriptions")
NABEH_STT_MODEL = _env("NABEH_STT_MODEL", "cohere-asr-arabic")
GROQ_STT_MODEL = _env("GROQ_STT_MODEL", "whisper-large-v3-turbo")
WITTIFY_ASR_URL = _env("WITTIFY_ASR_URL", "https://api.wittify.ai/asr")
# Wittify returns the transcript twice: as heard, and after a correction pass
# that fixes spelling and hamza, adds light punctuation and drops repeated
# words without changing the wording or the dialect. The corrected one is
# used unless this is switched off.
WITTIFY_ASR_ENHANCED = _env_bool("WITTIFY_ASR_ENHANCED", True)
# "ar" for both languages on purpose. Measured on this recogniser: set to "ar"
# it writes English speech in English, near verbatim, so a visitor can change
# language mid-call; set to "en" it invents text when handed Arabic.
STT_LANGUAGE = _env("STT_LANGUAGE", "ar")


def _stt_keys() -> dict[str, tuple[str, str]]:
    return {
        "nabeh": ("NABEH_API_KEY", NABEH_API_KEY),
        "wittify": ("WITTIFY_ASR_API_KEY", WITTIFY_ASR_API_KEY),
        "groq": ("GROQ_API_KEY", GROQ_API_KEY),
    }


def stt_order() -> list[str]:
    """The recognisers to try, in order: those named that have a key. With no
    key at all it is the first one named, whose missing key is then reported."""
    keys = _stt_keys()
    named = [name for name in STT_PROVIDER.replace(",", " ").split() if name in keys] or ["nabeh"]
    named = list(dict.fromkeys(named))
    return [name for name in named if keys[name][1]] or named[:1]


def stt_together() -> bool:
    return STT_PROVIDER == "auto" and bool(NABEH_API_KEY and GROQ_API_KEY)


def stt_model() -> str:
    """A label for what transcribes, for logs."""
    models = {"nabeh": NABEH_STT_MODEL, "wittify": "wittify-asr", "groq": GROQ_STT_MODEL}
    if stt_together():
        return f"{NABEH_STT_MODEL} + {GROQ_STT_MODEL}"
    return " > ".join(models[name] for name in stt_order())


def stt_key() -> tuple[str, str]:
    """(env var name, value) of the credential the first recogniser needs."""
    return _stt_keys()[stt_order()[0]]


# ── Language model ───────────────────────────────────────────────────────
# Any OpenAI-compatible endpoint. Each route is tried in order: Groq when its
# key is set, then Nabeh's fast deployment of the same model, then a second
# model there. A route that fails or stays silent hands over to the next, so
# one dead key or one slow deployment is a delay rather than a dead call.
GROQ_BASE_URL = _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_LLM_MODEL = _env("GROQ_LLM_MODEL", "openai/gpt-oss-120b")
NABEH_BASE_URL = _env("NABEH_BASE_URL", "https://brain-api.nabeh.app/v1")
NABEH_LLM_MODEL = _env("NABEH_LLM_MODEL", "gpt-oss-120b-Faster")
NABEH_LLM_FALLBACK = _env("NABEH_LLM_FALLBACK", "qwen3.8-flash-next")


@dataclass(frozen=True)
class LlmRoute:
    name: str
    base_url: str
    model: str
    key: str


def llm_routes() -> list[LlmRoute]:
    """Where to send a chat completion, in the order to try."""
    routes = []
    if GROQ_API_KEY:
        routes.append(LlmRoute("groq", GROQ_BASE_URL, GROQ_LLM_MODEL, GROQ_API_KEY))
    if NABEH_API_KEY:
        routes.append(LlmRoute("nabeh", NABEH_BASE_URL, NABEH_LLM_MODEL, NABEH_API_KEY))
        if NABEH_LLM_FALLBACK:
            routes.append(LlmRoute("nabeh-2", NABEH_BASE_URL, NABEH_LLM_FALLBACK, NABEH_API_KEY))
    return routes


# How long a route may take to produce its first word before the next is tried.
LLM_FIRST_TOKEN_TIMEOUT = _env_float("LLM_FIRST_TOKEN_TIMEOUT", 6.0)
# Low: the job is to repeat facts, and a freer model embroiders them.
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.1)
# A detailed reply is some 80 words, which is about 300 tokens in Arabic. The
# cap covers the model's own reasoning too, and the page tag comes last, so a
# reply cut short would promise a page and not show it.
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 1000)
# gpt-oss exposes a reasoning budget; "low" keeps time-to-first-token near 450 ms.
LLM_REASONING_EFFORT = _env("LLM_REASONING_EFFORT", "low")
# A detailed answer is where a model fills in what the facts leave out, so it gets
# more thought: of 42 detailed answers on 30 December 2026, "medium" made nothing
# up and "low" did in about five.
LLM_DETAIL_EFFORT = _env("LLM_DETAIL_EFFORT", "medium")
# It can think for 5 s, or until no room is left for an answer. With no word after
# this long, the question is asked again with the usual, quick effort.
LLM_THINK_TIMEOUT = _env_float("LLM_THINK_TIMEOUT", 2.5)
LLM_DETAIL_MAX_TOKENS = _env_int("LLM_DETAIL_MAX_TOKENS", 2500)

# ── Text-to-speech ───────────────────────────────────────────────────────
# Wittify TTS, a streaming WebSocket that stays open for the whole call and
# answers each line with raw PCM (s16le, mono, 48 kHz). It is the only
# synthesiser: every voice below is one of its own.
WITTIFY_URL = "wss://faseeh.wittify.ai/wittify_tts/v1/tts/stream"
WITTIFY_TTS_URL = _env("WITTIFY_TTS_URL", WITTIFY_URL)
# Wittify serves only Saudi Arabia: a server anywhere else, Render's included,
# gets a 403 whose body says this.
WITTIFY_ELSEWHERE = "Unavailable in Your Region"
# Who holds the connection. "server": this process, one for all calls.
# "browser": each caller's own page, for its own call, which works from any
# server as long as the caller is in Saudi Arabia. See `voice_by_browser`.
WITTIFY_VIA = _env("WITTIFY_VIA", "server").lower()
# The key those pages are given. Best a separate one, for speech only and with
# an expiry date, since whoever signs in can read it in their browser.
WITTIFY_BROWSER_API_KEY = _env("WITTIFY_BROWSER_API_KEY") or WITTIFY_TTS_API_KEY
# The four the vendor documented, then the ones the service itself announces
# in its `ready` message. It announces "yazeed" too, left out on purpose: that
# voice measures in the female range (about 210 Hz, against 120 Hz for
# "mohammed"), so "معك يزيد" would not match the voice the visitor hears.
WITTIFY_TTS_VOICES = (
    "jawaher", "raghad", "mohammed", "rakan", "danah", "reem", "abdulaziz", "muhannad",
    "aljawhara", "maha", "baraa",
)
WITTIFY_TTS_SAMPLE_RATE = 48_000
# The server can turn digits, dates and currency into spoken words itself.
# Off by default: everything sent for synthesis has already been through
# alat.speechnorm, so the voice reads the words the transcript shows.
WITTIFY_TTS_NORMALIZE = _env_bool("WITTIFY_TTS_NORMALIZE", False)
WITTIFY_TTS_DIALECT = _env("WITTIFY_TTS_DIALECT", "najdi")
# A label for the synthesiser, for logs and the health check.
TTS_MODEL = "wittify-tts"

# Every voice the agent may use, and the one it uses unless the UI says
# otherwise. The browser takes the server's default too, until the visitor
# picks a voice, so TTS_VOICE is the one place the default is decided. A
# voice that is not offered (an old .env naming a retired one) falls back to
# the default rather than leaving the agent with nothing to speak in.
TTS_VOICES = WITTIFY_TTS_VOICES
DEFAULT_TTS_VOICE = "danah"
# The name is written many ways; the service knows one.
_VOICE_SPELLINGS = dict.fromkeys(
    ("muhammad", "mohammad", "muhammed", "mohamed", "mohamad", "محمد"), "mohammed"
)


def voice_named(name: str) -> str:
    """The voice a setting means, or "" when there is none by that name."""
    name = name.strip().lower()
    name = _VOICE_SPELLINGS.get(name, name)
    return name if name in TTS_VOICES else ""


TTS_VOICE_SETTING = _env("TTS_VOICE", DEFAULT_TTS_VOICE)
TTS_VOICE = voice_named(TTS_VOICE_SETTING) or DEFAULT_TTS_VOICE


# The assistant introduces itself by name, and the name has to belong to the
# voice the visitor hears, so the persona follows the voice.
# voice -> (Arabic name, English name, grammatical gender)
PERSONAS: dict[str, tuple[str, str, str]] = {
    "jawaher": ("جواهر", "Jawaher", "f"),
    "raghad": ("رغد", "Raghad", "f"),
    "danah": ("دانة", "Danah", "f"),
    "reem": ("ريم", "Reem", "f"),
    "aljawhara": ("الجوهرة", "Aljawhara", "f"),
    "maha": ("مها", "Maha", "f"),
    "mohammed": ("محمد", "Mohammed", "m"),
    "rakan": ("راكان", "Rakan", "m"),
    "abdulaziz": ("عبدالعزيز", "Abdulaziz", "m"),
    "muhannad": ("مهند", "Muhannad", "m"),
    "baraa": ("براء", "Baraa", "m"),
}

LANGUAGES = ("ar", "en")
DEFAULT_LANGUAGE = _env("DEFAULT_LANGUAGE", "ar").lower()
if DEFAULT_LANGUAGE not in LANGUAGES:
    DEFAULT_LANGUAGE = "ar"


def persona(voice: str, language: str = "ar") -> tuple[str, str]:
    """(assistant's name in `language`, grammatical gender) for a voice."""
    arabic, english, gender = (
        PERSONAS.get((voice or "").lower()) or PERSONAS.get(TTS_VOICE) or PERSONAS[DEFAULT_TTS_VOICE]
    )
    return (english if language == "en" else arabic), gender


# ── Audio plumbing ───────────────────────────────────────────────────────
# The browser client's playback worklet is pinned to 16 kHz
# (web/src/voice/s2s-ws-client.js OUTPUT_SAMPLE_RATE), so everything we emit is
# resampled to this rate.
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 16_000

# ── Turn detection ───────────────────────────────────────────────────────
VAD_THRESHOLD = _env_float("VAD_THRESHOLD", 0.5)
VAD_MIN_SPEECH_MS = _env_int("VAD_MIN_SPEECH_MS", 200)
# How long a pause ends the visitor's turn. Directly on the critical path,
# so it is the first knob for perceived latency; below ~500 ms it starts
# cutting people off mid-sentence, which costs far more than it saves.
VAD_SILENCE_MS = _env_int("VAD_SILENCE_MS", 550)
# Audio kept from before the first frame that counts as speech. A soft first
# sound ("Who", "Where", "مين") scores as silence, so this has to reach past it.
VAD_SPEECH_PAD_MS = _env_int("VAD_SPEECH_PAD_MS", 550)
VAD_MAX_UTTERANCE_MS = _env_int("VAD_MAX_UTTERANCE_MS", 30_000)
# After the VAD calls the end of an utterance, wait this long for the
# visitor to carry on before treating it as a finished turn. People pause
# mid-thought ("أنا سددت…" … "الشهر اللي فات"), and answering each half
# separately is worse than a short wait. Nearly free: transcription of the
# first fragment runs during the window and takes longer than the window.
TURN_GRACE_MS = _env_int("TURN_GRACE_MS", 900)

# ── What the assistant knows ─────────────────────────────────────────────
KNOWLEDGE_FILE = Path(_env("KNOWLEDGE_FILE", str(REPO_ROOT / "data" / "alat_knowledge.md")))
LINKS_FILE = Path(_env("LINKS_FILE", str(REPO_ROOT / "data" / "links.json")))

# ── The fixed lines ──────────────────────────────────────────────────────
# Spoken word for word. {agent} is the persona's name, {role} its title in the
# right gender. The opening says it is a virtual assistant: a visitor should
# not be left thinking they reached a person.
OPENING = {
    "ar": _env("OPENING_AR", "أهلاً وسهلاً بك في آلات. معك {agent}، {role}. كيف أقدر أخدمك؟"),
    "en": _env("OPENING_EN", "Welcome to Alat. I'm {agent}, your virtual assistant. How can I help you today?"),
}
# The model ends a finished conversation with this line, and the server
# recognises it (see alat/script.py) to close the call.
FAREWELL = {
    "ar": _env("FAREWELL_AR", "شكراً لتواصلك مع آلات، في أمان الله."),
    "en": _env("FAREWELL_EN", "Thank you for visiting Alat. Goodbye."),
}
# Spoken when the model shows a page and says nothing with it.
PAGE_SHOWN = {
    "ar": "تفضل، الصفحة قدامك على الشاشة الحين.",
    "en": "Here you go, the page is on your screen now.",
}
# Said instead of the opening when a lost connection is picked up again.
RESUMED = {
    "ar": "رجع الاتصال. تفضل، نكمل من وين ما وقفنا.",
    "en": "We're connected again. Go ahead, we can carry on where we left off.",
}
# Said when an answer was kept short and did not get as far as its page.
REST_ON_PAGE = {
    "ar": "وباقي التفاصيل في الصفحة اللي على شاشتك.",
    "en": "The rest is on the page I've put on your screen.",
}
# Spoken when a turn fails outright: silence would look like a dropped line.
FAILURE_REPLY = {
    "ar": _env("FAILURE_REPLY_AR", "عذراً، صار خلل تقني مؤقت. ممكن تعيد كلامك؟"),
    "en": _env("FAILURE_REPLY_EN", "Sorry, I had a technical problem. Could you say that again?"),
}

# ── Call recording ───────────────────────────────────────────────────────
# One stereo WAV per call (visitor left, assistant right) plus a JSON sidecar
# with what the visitor wanted, for the dashboard. The page tells the visitor
# when this is on. In a container without a disk they last until the next deploy.
RECORDING_ENABLED = _env_bool("RECORDING_ENABLED", True)
RECORDINGS_DIR = _env("RECORDINGS_DIR", str(REPO_ROOT / "recordings"))
# The oldest recordings are deleted to stay under this size. 0 keeps them all.
RECORDINGS_MAX_MB = _env_int("RECORDINGS_MAX_MB", 0)
# A short structured summary (who they were, what they wanted, what could not
# be answered), written by the same model that held the call.
RECORDING_SUMMARY = _env_bool("RECORDING_SUMMARY", True)
RECORDING_SUMMARY_CHARS = _env_int("RECORDING_SUMMARY_CHARS", 6000)

# ── Server ───────────────────────────────────────────────────────────────
# One process serves the page, the dashboard and the realtime socket.
HOST = _env("HOST", "127.0.0.1")
PORT = _env_int("PORT", 7870)

# One shared passcode. Blank means no gate on the page; the dashboard, which
# holds visitors' recordings, then answers only on this computer.
APP_PASSCODE = _env("APP_PASSCODE")
APP_SESSION_TTL_S = _env_int("APP_SESSION_TTL_S", 43_200)
# Opens the page and the widget to everyone; the dashboard stays gated.
PUBLIC_CALLS = _env_bool("PUBLIC_CALLS", False)
# Sites allowed to show the widget in a frame, space separated.
EMBED_ORIGINS = tuple(_env("EMBED_ORIGINS").split())


def voice_by_browser() -> bool:
    """Whether callers' pages connect to Wittify themselves.

    Never without a passcode: the page is handed a key, and anyone could then
    open the page and take it.
    """
    return WITTIFY_VIA == "browser" and bool(APP_PASSCODE)


# A public page spends real money on every call, so both are capped.
MAX_CONCURRENT_CALLS = _env_int("MAX_CONCURRENT_CALLS", 8)
MAX_CALL_MINUTES = _env_float("MAX_CALL_MINUTES", 15)


def require(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or export {name} before starting."
        )
    return value
