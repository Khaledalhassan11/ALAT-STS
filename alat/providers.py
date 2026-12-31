"""Network-backed speech and language providers.

    STT  -> nabeh `cohere-asr-arabic` (default), Groq `whisper-large-v3-turbo`
            or Wittify ASR (Baseer)
    LLM  -> `gpt-oss-120b`, streamed, from the first route in
            config.llm_routes() that answers
    TTS  -> Wittify TTS over a streaming WebSocket

The HTTP providers share one `httpx.AsyncClient` with keep-alive, which
removes a TLS handshake from every turn. The streaming synthesiser keeps one
socket open for the life of the process for the same reason; with
WITTIFY_VIA=browser each call has its own instead, held by its caller's page.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import math
import re
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode

import httpx
import numpy as np
from scipy.signal import firwin, lfilter, resample_poly
from websockets.asyncio.client import connect as _ws_connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidHandshake, InvalidStatus
from websockets.protocol import State

from alat import config

logger = logging.getLogger(__name__)

# The ASR gateway sits behind Cloudflare, which 403s the default client UA.
_HEADERS = {"User-Agent": "alat-voice-agent/1.0"}

# How many times to go through the chat routes before giving up, and how long
# a stream may stall once it has started.
LLM_ROUNDS = 2
LLM_STALL_TIMEOUT = 15.0
# How many times to send an utterance to Wittify ASR, and the pause before a
# retry (times the attempt). Only its 503 is retried: the service documents
# it as the GPU briefly out of memory under load, safe to try again.
STT_ATTEMPTS = 3
STT_RETRY_DELAY = 1.0
# How long to wait for Wittify ASR's answer. An utterance is at most half a
# minute of audio and takes it a second or two; a stuck service would
# otherwise hold the visitor's turn for the shared client's full minute.
STT_TIMEOUT = 20.0

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0),
            headers=_HEADERS,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
        )
    return _client


async def aclose() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None
    await wittify.aclose()


# ── Audio helpers ────────────────────────────────────────────────────────


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def resample_pcm16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Band-limited resample. Wittify emits 48 kHz; the browser wants 16 kHz."""
    if src_rate == dst_rate:
        return samples
    from math import gcd

    divisor = gcd(src_rate, dst_rate)
    resampled = resample_poly(samples.astype(np.float32), dst_rate // divisor, src_rate // divisor)
    return np.clip(resampled, -32768, 32767).astype(np.int16)


# ── Speech to text ───────────────────────────────────────────────────────


# Whisper emits stock phrases when handed near-silence — subtitle credits and
# sign-off lines from its training data. They arrive as confident transcripts,
# so a short utterance matching one is dropped rather than treated as speech.
_HALLUCINATIONS = (
    "ترجمة نانسي قنقر",
    "ترجمة",
    "اشترك في القناة",
    "شكرا للمشاهدة",
    "شكرا لكم على المشاهدة",
    "شكرا على المشاهدة",
    "الحمد لله رب العالمين",
    "أشكركم على حسن الاستماع",
    "انتهى الفيديو",
    "subtitles by",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "amara.org",
)

# Below this, a transcript is too short to carry a real question and is the
# length at which the stock phrases show up. Except the short answers people
# do give: dropping "لا" or "no" would leave the assistant waiting for a reply
# it has already had.
_MIN_MEANINGFUL_CHARS = 3
_SHORT_ANSWERS = frozenset({"لا", "اي", "إي", "أي", "نو", "no", "ok", "hi", "ya"})


def looks_hallucinated(text: str, audio_seconds: float) -> bool:
    """True if `text` is probably Whisper filling in silence."""
    stripped = text.strip().strip(".،,!?؟").casefold()
    if not stripped:
        return True
    if len(stripped) < _MIN_MEANINGFUL_CHARS:
        return stripped not in _SHORT_ANSWERS

    for phrase in _HALLUCINATIONS:
        folded = phrase.casefold()
        # An exact-ish match on a short utterance is the signature. A long
        # answer that merely contains "ترجمة" is left alone.
        if stripped == folded or (folded in stripped and len(stripped) < len(folded) + 12):
            return True

    # Speech runs at roughly 8-20 characters per second. Far more text than the
    # audio could contain means the model invented it.
    if audio_seconds > 0 and len(stripped) / audio_seconds > 40:
        return True
    return False


# How long a recogniser may take before the next one is asked. They normally
# answer in about a second. The last in line gets STT_TIMEOUT.
STT_HANDOVER = 4.0
# How long one that failed is asked last, so an outage costs one wait and not
# one per sentence.
STT_BENCH = 30.0
_stt_benched: dict[str, float] = {}


async def transcribe(pcm16: bytes, sample_rate: int = config.INPUT_SAMPLE_RATE) -> str:
    """Transcribe one utterance of PCM16 mono audio, in the language it was spoken in."""
    wav = pcm16_to_wav(pcm16, sample_rate)
    if config.stt_together():
        text = await _transcribe_both(wav)
        return "" if _stuck(text) else _tidy_transcript(text)

    now = time.monotonic()
    order = sorted(config.stt_order(), key=lambda name: _stt_benched.get(name, 0.0) > now)
    failure: Exception | None = None
    for place, name in enumerate(order, 1):
        last = place == len(order)
        try:
            text = await asyncio.wait_for(_RECOGNISERS[name](wav), None if last else STT_HANDOVER)
        except Exception as exc:  # noqa: BLE001 - whatever it was, the next one may work
            _stt_benched[name] = time.monotonic() + STT_BENCH
            failure = exc
            logger.warning("%s did not transcribe (%r)%s", name, exc, "" if last else f"; asking {order[place]}")
            continue
        _stt_benched.pop(name, None)
        if not _stuck(text):
            return _tidy_transcript(text)
        logger.warning("%s got stuck in a loop%s", name, "" if last else f"; asking {order[place]}")
    if failure:
        raise failure
    return ""


async def _upload(url: str, key: str, wav: bytes, **fields: str) -> dict:
    response = await client().post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"temperature": "0", **fields},
        timeout=httpx.Timeout(STT_TIMEOUT, connect=10.0),
    )
    response.raise_for_status()
    return response.json()


async def _transcribe_nabeh(wav: bytes) -> str:
    key = config.require("NABEH_API_KEY", config.NABEH_API_KEY)
    body = await _upload(
        config.NABEH_STT_URL, key, wav,
        model=config.NABEH_STT_MODEL, language=config.STT_LANGUAGE, response_format="json",
    )
    return (body.get("text") or "").strip()


# Told this, Whisper writes "Alat" where it otherwise writes Allah, Anna or
# "a lot". It also starts hearing Arabic as English, so the hint is only for the
# spelling of a sentence that was found to be English without it.
_ENGLISH_NAMES = (
    "A visitor is asking about Alat, a Saudi company, and its partners Lenovo, TK Elevator, SoftBank and Carrier."
)


async def _transcribe_groq(wav: bytes, **hint: str) -> tuple[str, str]:
    """The words, and the language Whisper took them for. It is not told the
    language: told "ar", it turns English into invented Arabic."""
    key = config.require("GROQ_API_KEY", config.GROQ_API_KEY)
    body = await _upload(
        f"{config.GROQ_BASE_URL}/audio/transcriptions", key, wav,
        model=config.GROQ_STT_MODEL, response_format="verbose_json", **hint,
    )
    return (body.get("text") or "").strip(), str(body.get("language") or "").casefold()


async def _transcribe_groq_named(wav: bytes) -> tuple[str, str]:
    """As above, with the company's name spelled right in English."""
    plain = asyncio.create_task(_transcribe_groq(wav))
    named = asyncio.create_task(_transcribe_groq(wav, prompt=_ENGLISH_NAMES))
    try:
        heard, language = await plain
        if language in _ENGLISH and len(heard.split()) >= _ENGLISH_SENTENCE_WORDS:
            with contextlib.suppress(Exception):
                spelled, spelled_as = await asyncio.wait_for(named, STT_WAIT_FOR_NAMES)
                # Only a respelling: anything else is the hint talking.
                if spelled_as in _ENGLISH and abs(len(spelled.split()) - len(heard.split())) <= 1:
                    heard = spelled
        return heard, language
    finally:
        for task in (plain, named):
            task.cancel()
        await asyncio.gather(plain, named, return_exceptions=True)


_ENGLISH = {"english", "en"}
# Fewer words than this and Whisper's idea of the language is a guess.
_ENGLISH_SENTENCE_WORDS = 3
# Whisper normally answers first. When it has not, how long Nabeh's words wait
# for it, and how long Whisper's wait for Nabeh.
STT_WAIT_FOR_GROQ = 0.7
STT_WAIT_FOR_NABEH = 6.0
STT_WAIT_FOR_NAMES = 0.4


async def _transcribe_both(wav: bytes) -> str:
    """Each recogniser for the language it is good at. An English sentence does
    not wait for Nabeh, which would translate it or lose it in noise."""
    nabeh = asyncio.create_task(_transcribe_nabeh(wav))
    groq = asyncio.create_task(_transcribe_groq_named(wav))
    try:
        await asyncio.wait({nabeh, groq}, return_when=asyncio.FIRST_COMPLETED)
        if not groq.done():
            # A failed Nabeh is no reason to hurry Groq.
            await asyncio.wait({groq}, timeout=STT_TIMEOUT if nabeh.exception() else STT_WAIT_FOR_GROQ)
        heard, language = "", ""
        if groq.done() and not groq.exception():
            heard, language = groq.result()
            if language in _ENGLISH and len(heard.split()) >= _ENGLISH_SENTENCE_WORDS:
                return heard
        await asyncio.wait({nabeh}, timeout=STT_WAIT_FOR_NABEH if heard else STT_TIMEOUT)
        if nabeh.done() and not nabeh.exception():
            return nabeh.result()
        if heard:
            logger.warning("Nabeh did not transcribe; using Groq's words")
            return heard
        if nabeh.done():
            raise nabeh.exception()  # type: ignore[misc]
        raise RuntimeError("Speech recognition did not answer")
    finally:
        for task in (nabeh, groq):
            if not task.done():
                task.cancel()
            else:
                task.exception()  # Seen, so asyncio does not log it as lost.


_RECOGNISERS = {
    "nabeh": lambda wav: _transcribe_nabeh(wav),
    "wittify": lambda wav: _transcribe_wittify(wav),
    "groq": lambda wav: _groq_words(wav),
}


async def _groq_words(wav: bytes) -> str:
    return (await _transcribe_groq(wav))[0]


def _stuck(text: str) -> bool:
    """A recogniser repeating itself: "(القانون): (القانون): (القانون): ..." """
    words = text.split()
    return len(words) >= 6 and len(set(words)) <= len(words) // 4


# Nabeh's notes about a clip with no words in it: "@@@فراغ", "@@@ضوضاء".
_NOTE = re.compile(r"@@@\S*|\ufffd")
# Names every recogniser gets wrong in the same few ways. The visitor sees the
# transcript, so they are put right here and not left for the model to guess.
_NAMES = (
    (re.compile(r"\b(?:Aladdin|Aladd|Alad|Allad|Allat|Allet|Allert|Allard|Alatt|Alet|Alip|Alit|Elat)\b", re.IGNORECASE), "Alat"),
    (re.compile(r"\b(does|did) (?:Allah|Anna)\b", re.IGNORECASE), r"\1 Alat"),
    (re.compile(r"(?<!\w)[آا]لاس(?!\w)"), "آلات"),
    (re.compile(r"لونوفو"), "لينوفو"),
    (re.compile(r"مصنع المصاح[فب]"), "مصنع المصاعد"),
)


def _tidy_transcript(text: str) -> str:
    text = _NOTE.sub("", text).strip()
    for pattern, name in _NAMES:
        text = pattern.sub(name, text)
    return text


async def _transcribe_wittify(wav: bytes) -> str:
    """Wittify ASR (Baseer): one multipart upload per utterance.

    Its key travels in a header of its own rather than as a bearer token, and
    the answer carries the transcript as heard plus a corrected copy.
    """
    key = config.require("WITTIFY_ASR_API_KEY", config.WITTIFY_ASR_API_KEY)
    for attempt in range(1, STT_ATTEMPTS + 1):
        try:
            response = await client().post(
                config.WITTIFY_ASR_URL,
                headers={"Faheem-API-Key": key},
                files={"file": ("audio.wav", wav, "audio/wav")},
                data={
                    "language": config.STT_LANGUAGE,
                    "word_timestamps": "false",
                    "enable_diarization": "false",
                },
                timeout=httpx.Timeout(STT_TIMEOUT, connect=10.0),
            )
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"Wittify ASR did not answer within {STT_TIMEOUT:.0f}s") from exc
        if response.status_code != 503 or attempt == STT_ATTEMPTS:
            break
        delay = STT_RETRY_DELAY * attempt
        logger.warning("Wittify ASR busy (503) — retrying in %.1fs (attempt %d)", delay, attempt)
        await asyncio.sleep(delay)

    if response.status_code >= 400:
        raise RuntimeError(_wittify_asr_failure(response))
    body = response.json()
    text = body.get("enhanced_text") if config.WITTIFY_ASR_ENHANCED else ""
    return (text or body.get("text") or "").strip()


def _wittify_asr_failure(response: httpx.Response) -> str:
    """What went wrong, in words fit for the browser, which shows it."""
    status = response.status_code
    if status == 401:
        return "Wittify ASR refused the API key (401)"
    # A 500 carries a raw Python traceback and a 413 the proxy's HTML page;
    # neither belongs in front of the presenter.
    if status >= 500 or status == 413:
        return f"Wittify ASR failed ({status})"
    return f"Wittify ASR failed ({status}): {response.text[:300]}"


# ── Language model ───────────────────────────────────────────────────────


class _RouteFailed(Exception):
    """This route could not answer; `bench` is how long to leave it alone."""

    def __init__(self, message: str, *, bench: float) -> None:
        super().__init__(message)
        self.bench = bench


# Route name -> when it may be tried first again. A dead key would otherwise
# cost every single turn a wasted round trip.
_benched: dict[str, float] = {}


def _routes_in_order() -> list[config.LlmRoute]:
    """Healthy routes first, then the benched ones as a last resort."""
    now = time.monotonic()
    return sorted(config.llm_routes(), key=lambda route: _benched.get(route.name, 0) > now)


async def stream_chat(
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    effort: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """Stream a chat completion as `{"text": str}` events.

    With an `effort`, the first request thinks that much harder, but only for
    LLM_THINK_TIMEOUT, and only on the main route: the backups are slower.
    Every request after it is a quick one: the visitor has waited long enough.
    """
    if not config.llm_routes():
        raise RuntimeError("No language model key is set. Put GROQ_API_KEY or NABEH_API_KEY in .env.")

    last: Exception | None = None
    deeper = bool(effort) and _routes_in_order()[0].name == config.llm_routes()[0].name
    for round_ in range(-1 if deeper else 0, LLM_ROUNDS):
        if round_ > 0:
            await asyncio.sleep(0.4)
        thinking = round_ < 0
        for route in _routes_in_order()[: 1 if thinking else None]:
            # Handing over is only safe before the first word reaches the
            # caller; after that the start of the answer would be said twice.
            yielded = False
            try:
                async with aclosing(
                    _stream_once(route, messages, temperature, max_tokens, effort if thinking else "")
                ) as events:
                    while True:
                        first = config.LLM_THINK_TIMEOUT if thinking else config.LLM_FIRST_TOKEN_TIMEOUT
                        limit = LLM_STALL_TIMEOUT if yielded else first
                        try:
                            async with asyncio.timeout(limit):
                                event = await anext(events)
                        except StopAsyncIteration:
                            break
                        except TimeoutError as exc:
                            # Still thinking is not out of order: the same route is asked next.
                            bench = 0 if thinking and not yielded else 60
                            raise _RouteFailed(f"no answer within {limit:g}s", bench=bench) from exc
                        yielded = True
                        yield event
            except (_RouteFailed, httpx.TransportError) as exc:
                last = exc
                if yielded:
                    raise RuntimeError(f"The language model stopped mid-answer ({route.name}): {exc}") from exc
                _benched[route.name] = time.monotonic() + getattr(exc, "bench", 30)
                logger.warning("LLM route %s failed (%s); trying the next", route.name, exc)
                continue
            if yielded:
                _benched.pop(route.name, None)
                return
            last = RuntimeError(f"{route.name} returned an empty answer")
            logger.warning("LLM route %s returned an empty answer; trying the next", route.name)
    raise RuntimeError(f"No language model answered: {last}") from last


async def _stream_once(
    route: config.LlmRoute,
    messages: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int | None,
    effort: str = "",
) -> AsyncIterator[dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": route.model,
        "messages": messages,
        "stream": True,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.LLM_MAX_TOKENS if max_tokens is None else max_tokens,
    }
    if config.LLM_REASONING_EFFORT and "gpt-oss" in route.model:
        payload["reasoning_effort"] = effort or config.LLM_REASONING_EFFORT

    started = False
    async with client().stream(
        "POST",
        f"{route.base_url}/chat/completions",
        headers={"Authorization": f"Bearer {route.key}"},
        json=payload,
    ) as response:
        if response.status_code >= 400:
            body = (await response.aread()).decode(errors="replace")
            # A refused key stays refused; anything else may pass in a moment.
            bench = 300 if response.status_code in (401, 403) else 20
            raise _RouteFailed(f"HTTP {response.status_code}: {body[:200]}", bench=bench)

        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                event = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            # `reasoning` deltas are the model thinking and are never spoken.
            content = ((choices[0].get("delta") or {}).get("content")) if choices else None
            if content and not started:
                content = content.lstrip()
            if content:
                started = True
                yield {"text": content}


# ── Text to speech ───────────────────────────────────────────────────────

# Why the last line could not be spoken, or "" once one has been since.
# The call page shows it, so an agent that has gone silent says why.
last_tts_error = ""


AudioSink = Callable[[np.ndarray], Awaitable[None]]


class _Decimator:
    """Brings a stream down to OUTPUT_SAMPLE_RATE block by block.

    Filtering each block on its own would click at every join, so the filter's
    state and the sampling phase carry over from one block to the next.
    """

    TAPS = 73

    def __init__(self, rate: int) -> None:
        self.factor, rest = divmod(rate, config.OUTPUT_SAMPLE_RATE)
        if rest or not self.factor:
            raise ValueError(f"{rate} Hz is not a multiple of {config.OUTPUT_SAMPLE_RATE} Hz")
        self._taps = firwin(self.TAPS, 0.92 / self.factor) if self.factor > 1 else np.ones(1)
        self._state = np.zeros(self._taps.size - 1)
        self._phase = 0

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        if self.factor == 1 or not samples.size:
            return samples
        filtered, self._state = lfilter(self._taps, 1.0, samples.astype(np.float64), zi=self._state)
        out = filtered[self._phase :: self.factor]
        self._phase = (self._phase - samples.size) % self.factor
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


async def synthesize(
    text: str, voice: str | None = None, on_audio: AudioSink | None = None,
    link: WittifyLink | None = None,
) -> np.ndarray:
    """Synthesise one line of Arabic or English as PCM16 at OUTPUT_SAMPLE_RATE.

    `on_audio` is handed each block the moment the service has generated it,
    which is a second or more before the line is complete. The whole line is
    returned either way. `link` is the call's own way to the service, if it
    has one; without it the server's is used.

    Normalisation happens here rather than at the call sites so every route to
    the synthesiser, streamed answers and fixed lines alike, gets the same
    treatment, and the on-screen transcript keeps the readable
    digits.
    """
    from alat.speechnorm import normalize

    text = normalize(text)
    if not text:
        return np.zeros(0, dtype=np.int16)

    chosen = (voice or config.TTS_VOICE).lower()
    if chosen not in config.TTS_VOICES:
        logger.warning("Unknown voice %r; falling back to %r", chosen, config.TTS_VOICE)
        chosen = config.TTS_VOICE

    global last_tts_error
    try:
        samples, rate = await (link or wittify).synthesize(text, chosen, on_audio)
    except Exception as exc:
        if link is None:  # What one caller's browser cannot do says nothing about the server.
            last_tts_error = str(exc)
        raise
    if link is None:
        last_tts_error = ""
    return resample_pcm16(samples, rate, config.OUTPUT_SAMPLE_RATE)


class WittifyLineError(RuntimeError):
    """The service refused one line (bad text, unknown voice); the socket is fine."""


class WittifyRefused(RuntimeError):
    """The service turned the connection down at once, so asking again costs no time."""


class BrowserVoiceError(RuntimeError):
    """The caller's browser has no line to the service. The page says so in its own words."""

    reason = "browser"


class BrowserLink:
    """The way to Wittify through one caller's browser (WITTIFY_VIA=browser).

    Wittify answers only inside Saudi Arabia, and this server may be elsewhere.
    So the caller's page holds the socket, in web/src/voice/wittify-relay.js,
    and passes on what goes over it as events on the call's own line:

      out  wittify.open {id, url} · wittify.send {id, data} · wittify.close {id}
      in   wittify.message {id, data} · wittify.audio {id, audio} · wittify.closed {id, code}

    What is said, and when it stops, is still decided here. The url carries the
    key, so one of these is made only for a caller who has signed in.
    """

    def __init__(self, send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._send = send
        self._socket: BrowserSocket | None = None
        self._opened = 0

    async def open(self) -> BrowserSocket:
        key = config.require("WITTIFY_TTS_API_KEY", config.WITTIFY_BROWSER_API_KEY)
        self._opened += 1  # The page drops the socket before this one.
        self._socket = BrowserSocket(self._send, self._opened)
        url = f"{config.WITTIFY_URL}?{urlencode({'api_key': key})}"
        await self._send({"type": "wittify.open", "id": self._opened, "url": url})
        return self._socket

    def receive(self, event: dict[str, Any]) -> None:
        """An event from the page. One about an earlier socket is too late to matter."""
        if self._socket is not None and event.get("id") == self._socket.id:
            self._socket.receive(event)


class BrowserSocket:
    """One such socket, with as much of a websockets connection as WittifyLink uses."""

    def __init__(self, send: Callable[[dict[str, Any]], Awaitable[None]], number: int) -> None:
        self.id = number
        self.state = State.OPEN
        self._send = send
        self._inbox: asyncio.Queue[str | bytes | None] = asyncio.Queue()

    def receive(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "wittify.audio":
            with contextlib.suppress(ValueError, TypeError):
                self._inbox.put_nowait(base64.b64decode(event.get("audio") or ""))
        elif kind == "wittify.message":
            self._inbox.put_nowait(str(event.get("data") or ""))
        elif kind == "wittify.closed":
            self._shut()

    def _shut(self) -> None:
        self.state = State.CLOSED
        self._inbox.put_nowait(None)  # Wakes whoever is waiting for a message.

    async def recv(self) -> str | bytes:
        over = self.state is State.CLOSED and self._inbox.empty()
        message = None if over else await self._inbox.get()
        if message is None:
            raise ConnectionClosedError(None, None)
        return message

    async def send(self, data: str) -> None:
        if self.state is State.CLOSED:
            raise ConnectionClosedError(None, None)
        await self._send({"type": "wittify.send", "id": self.id, "data": data})

    async def close(self) -> None:
        if self.state is State.OPEN:
            self._shut()
            await self._send({"type": "wittify.close", "id": self.id})


class WittifyLink:
    """One streaming connection to Wittify TTS.

    Either the server's own, shared by every call, or one that belongs to a
    single call and runs through its caller's browser (`BrowserLink`).

    The service asks for a single long-lived socket per client rather than a
    connection per line, and runs one synthesis at a time on it: its audio
    frames carry no request id, so two lines in flight could not be told
    apart. A lock therefore serialises callers.

    Each line is sent as a `synthesize` message and answered with `start`,
    raw PCM frames and `end`. A line cut short by a barge-in is cancelled on
    the socket and the rest of its frames drained in the background, so the
    next line finds the socket idle rather than paying for a reconnect. A
    socket the server closed while idle is reopened once, transparently, and
    `keep_connected` reopens it before anyone needs it.
    """

    # How long to wait for the next message of a line. Generation streams as
    # it goes, so the gap between two frames is short even for a long text.
    RECV_TIMEOUT = 30.0
    OPEN_TIMEOUT = 6.0
    # Through a browser anything can stop answering without a word, and the
    # visitor is told so rather than left waiting.
    BROWSER_RECV_TIMEOUT = 6.0
    # The page's socket is tried twice, this far apart, within OPEN_TIMEOUT.
    BROWSER_PAUSE = 0.5
    # After a failed connection, how long lines fail at once instead of each
    # waiting out the timeout again: the visitor reads the reply meanwhile.
    RETRY_AFTER = 8.0
    # How often `keep_connected` looks, and the longest it waits between tries.
    CHECK_EVERY = 5.0
    CHECK_AT_MOST = 60.0
    # How long a cancelled line is given to acknowledge before the socket is
    # given up on; the service answers a cancel at once.
    DRAIN_TIMEOUT = 3.0

    def __init__(self, browser: BrowserLink | None = None) -> None:
        self._browser = browser
        self._conn: Any = None
        self._rate = config.WITTIFY_TTS_SAMPLE_RATE
        self._lock = asyncio.Lock()
        self._draining: asyncio.Task | None = None
        self._lines = 0
        # Until when lines fail at once, and why; when `keep_connected` may try
        # again; and how many failures there were since a line was last spoken.
        self._down_until = 0.0
        self._down: RuntimeError | None = None
        self._retry_at = 0.0
        self._failures = 0

    # ── connection ───────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self._conn is not None

    async def _dial(self) -> Any:
        """The server's own connection."""
        key = config.require("WITTIFY_TTS_API_KEY", config.WITTIFY_TTS_API_KEY)
        try:
            return await _ws_connect(
                config.WITTIFY_TTS_URL,
                additional_headers={"X-API-Key": key},
                user_agent_header=_HEADERS["User-Agent"],
                open_timeout=self.OPEN_TIMEOUT,
                max_size=None,
            )
        except InvalidStatus as exc:
            status = exc.response.status_code
            if config.WITTIFY_ELSEWHERE.encode() in (exc.response.body or b""):
                raise WittifyRefused(
                    f"Wittify does not serve the region this server is in (HTTP {status}). "
                    "The key is not the problem: set WITTIFY_VIA=browser"
                ) from exc
            if status in (401, 403):
                # How the service answers a key it does not accept: at the
                # handshake, not with the close code 1008 its doc describes.
                raise WittifyRefused(f"Wittify TTS refused the key (HTTP {status})") from exc
            raise WittifyRefused(f"Wittify TTS refused the connection (HTTP {status})") from exc
        except (InvalidHandshake, OSError, asyncio.TimeoutError) as exc:
            raise RuntimeError(f"Wittify TTS is unreachable: {exc}") from exc

    async def _ready(self, conn: Any) -> Any:
        """`conn`, once the service has said it is ready."""
        try:
            async with asyncio.timeout(self.OPEN_TIMEOUT):
                first = await conn.recv()
        except ConnectionClosed as exc:
            # 1008: the key was refused. 1013: the model is still loading.
            code = exc.rcvd.code if exc.rcvd else None
            reason = {1008: "the API key was refused", 1013: "the model is still loading, retry shortly"}
            raise RuntimeError(
                f"Wittify TTS closed the connection ({code}): {reason.get(code, exc.rcvd.reason if exc.rcvd else exc)}"
            ) from exc
        except TimeoutError as exc:
            await conn.close()
            raise RuntimeError("Wittify TTS did not say ready") from exc
        except asyncio.CancelledError:
            asyncio.ensure_future(self._close_quietly(conn))
            raise

        ready = json.loads(first) if isinstance(first, str) else {}
        if ready.get("type") != "ready":
            await conn.close()
            raise RuntimeError(f"Wittify TTS did not say ready: {str(first)[:120]}")
        self._rate = int(ready.get("sample_rate") or config.WITTIFY_TTS_SAMPLE_RATE)
        logger.info(
            "Wittify TTS connected%s (%d Hz, voices: %s)",
            " through the caller's browser" if self._browser else "",
            self._rate, ", ".join(ready.get("voices") or []),
        )
        return conn

    async def _open(self) -> Any:
        if self._browser is None:
            return await self._ready(await self._dial())
        config.require("WITTIFY_TTS_API_KEY", config.WITTIFY_BROWSER_API_KEY)
        failure = "no answer from the page"
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(self.OPEN_TIMEOUT):
                for pause in (self.BROWSER_PAUSE, 0):
                    try:
                        return await self._ready(await self._browser.open())
                    except RuntimeError as exc:
                        failure = str(exc)
                        await asyncio.sleep(pause)
        # A browser is not told why a socket was refused, so neither are we.
        logger.warning("The caller's browser could not reach Wittify (%s)", failure)
        raise BrowserVoiceError(
            "the caller's browser could not reach Wittify, which answers only "
            "inside Saudi Arabia, and only a key it knows"
        )

    async def _acquire(self, *, again: bool = False) -> Any:
        """The socket, reopened if needed: even after a recent failure, if
        `again`. Called with the lock held."""
        if self._draining is not None:
            # A cancelled line is still being flushed; it is quicker to wait
            # for that than to open a second socket.
            try:
                async with asyncio.timeout(self.DRAIN_TIMEOUT):
                    await asyncio.shield(self._draining)
            except Exception:  # noqa: BLE001 - the drain reports itself
                pass
        if self._conn is None:
            if not again:
                self._fail_if_down()
            try:
                self._conn = await self._open()
            except RuntimeError as exc:
                self._mark_down(exc)
                raise
            self._down_until = 0.0
        return self._conn

    def _mark_down(self, exc: RuntimeError) -> None:
        now = time.monotonic()
        self._retry_at = now + min(self.CHECK_EVERY * 2**self._failures, self.CHECK_AT_MOST)
        self._failures = min(self._failures + 1, 8)
        self._down = exc
        if self._browser is not None:
            # Until `keep_connected` has it back, which every such call runs:
            # no line waits for what the one before it has just waited for.
            self._down_until = math.inf
        elif not isinstance(exc, WittifyRefused):
            self._down_until = now + self.RETRY_AFTER

    def _fail_if_down(self) -> None:
        if self._down is not None and time.monotonic() < self._down_until:
            raise type(self._down)(str(self._down))

    def _drop(self, conn: Any) -> None:
        """Forget `conn`; closing it is nobody's wait."""
        if self._conn is conn:
            self._conn = None
        asyncio.ensure_future(self._close_quietly(conn))

    @staticmethod
    async def _close_quietly(conn: Any) -> None:
        try:
            await conn.close()
        except Exception:  # noqa: BLE001 - already gone is fine
            pass

    async def keep_connected(self) -> None:
        """Open the socket before it is needed, and again whenever it drops.

        For the server's own, as long as it runs: otherwise the first to find
        out is the next visitor, whose greeting waits for the reconnect. For
        one through a browser, from the start of the call to its end.
        """
        if self._browser is None:
            await asyncio.sleep(self.CHECK_EVERY)  # The first line at boot opens it.
        while True:
            # A line being spoken looks after the socket itself.
            if not self._lock.locked() and time.monotonic() >= self._retry_at:
                async with self._lock:
                    if self._conn is not None and self._conn.state in (State.CLOSING, State.CLOSED):
                        logger.info("Wittify TTS socket was closed while idle; reconnecting")
                        self._drop(self._conn)
                    try:
                        await self._acquire(again=True)
                    except Exception as exc:  # noqa: BLE001 - tried again, for as long as it takes
                        logger.warning("No voice (%s); trying again in the background", exc)
            await asyncio.sleep(self.CHECK_EVERY)

    async def aclose(self) -> None:
        if self._draining is not None:
            self._draining.cancel()
        conn, self._conn = self._conn, None
        if conn is not None:
            await self._close_quietly(conn)

    # ── synthesis ────────────────────────────────────────────────────────

    async def synthesize(
        self, text: str, voice: str, on_audio: AudioSink | None = None
    ) -> tuple[np.ndarray, int]:
        """PCM16 mono at the service's rate, for one line of dialogue."""
        played = False

        async def sink(block: np.ndarray) -> None:
            nonlocal played
            played = True
            await on_audio(block)

        self._fail_if_down()  # Before the lock, which a reconnect may be holding.
        async with self._lock:
            for attempt in (1, 2):
                conn = await self._acquire()
                self._lines += 1
                request_id = f"line-{self._lines}"
                request = {
                    "type": "synthesize",
                    "request_id": request_id,
                    "text": text,
                    "voice": voice,
                    "normalize": config.WITTIFY_TTS_NORMALIZE,
                    "dialect": config.WITTIFY_TTS_DIALECT,
                }
                try:
                    await conn.send(json.dumps(request, ensure_ascii=False))
                    samples, rate = await self._collect(conn, request_id, sink if on_audio else None)
                    self._failures = 0
                    if on_audio and not played and samples.size:
                        # A rate the block-by-block path cannot handle.
                        await on_audio(resample_pcm16(samples, rate, config.OUTPUT_SAMPLE_RATE))
                    return samples, rate
                except ConnectionClosed as exc:
                    self._drop(conn)
                    if attempt == 2 or played:
                        raise RuntimeError(f"Wittify TTS connection lost: {exc}") from exc
                    # The server drops a socket it considers idle; nothing of
                    # this line has been heard yet, so trying again is safe.
                    logger.info("Wittify TTS socket was closed (%s); reconnecting", exc)
                except asyncio.CancelledError:
                    # A barge-in. The server keeps streaming the rest of the
                    # line unless told to stop, and those frames would be
                    # mistaken for the next line's.
                    self._conn = None
                    self._draining = asyncio.ensure_future(self._cancel(conn, request_id))
                    raise
                except WittifyLineError:
                    raise
                except Exception as exc:
                    # Anything else leaves the socket in a state nobody can
                    # vouch for: a half-read line, a stalled stream.
                    self._drop(conn)
                    if isinstance(exc, BrowserVoiceError):
                        self._mark_down(exc)
                    raise
        raise AssertionError("unreachable")

    async def _collect(
        self, conn: Any, request_id: str, sink: AudioSink | None
    ) -> tuple[np.ndarray, int]:
        pcm = bytearray()
        rate = self._rate
        started = False
        handed = 0  # bytes of `pcm` already given to the sink
        decimate: _Decimator | None = None
        patience = self.RECV_TIMEOUT if self._browser is None else self.BROWSER_RECV_TIMEOUT
        while True:
            # Not `wait_for`: on Python 3.11 it can swallow a cancellation that
            # lands in the same tick as a frame, and the barge-in would be lost.
            try:
                async with asyncio.timeout(patience):
                    message = await conn.recv()
            except TimeoutError as exc:
                quiet = f"Wittify TTS went quiet for {patience:.0f}s mid-line"
                if self._browser is not None:
                    raise BrowserVoiceError(f"{quiet}, through the caller's browser") from exc
                raise RuntimeError(quiet) from exc
            if isinstance(message, (bytes, bytearray, memoryview)):
                if not started:
                    continue  # Frames carry no id: before our `start` they are another line's.
                pcm.extend(message)
                # A frame may end half way through a sample.
                whole = len(pcm) - len(pcm) % 2
                if sink is not None and whole > handed and rate % config.OUTPUT_SAMPLE_RATE == 0:
                    decimate = decimate or _Decimator(rate)
                    block = np.frombuffer(bytes(pcm[handed:whole]), dtype=np.int16)
                    handed = whole
                    await sink(decimate(block))
                continue
            event = json.loads(message)
            kind = event.get("type")
            if event.get("request_id") not in (None, request_id):
                continue  # The tail of an earlier line.
            if kind == "start":
                started = True
                rate = int(event.get("sample_rate") or rate)
            elif kind == "end":
                if event.get("cancelled"):
                    raise WittifyLineError("Wittify TTS cancelled the line")
                break
            elif kind == "error":
                raise WittifyLineError(
                    f"Wittify TTS failed ({event.get('code')}): {event.get('message')}"
                )
            # ready / pong: nothing to do.
        if len(pcm) % 2:
            del pcm[-1]
        return np.frombuffer(bytes(pcm), dtype=np.int16), rate

    async def _cancel(self, conn: Any, request_id: str) -> None:
        """Stop a cut-short line and flush its frames, then hand the socket back."""
        me = asyncio.current_task()
        cancel = json.dumps({"type": "cancel", "request_id": request_id})
        try:
            await conn.send(cancel)
            while True:
                async with asyncio.timeout(self.DRAIN_TIMEOUT):
                    message = await conn.recv()
                if isinstance(message, (bytes, bytearray, memoryview)):
                    continue
                event = json.loads(message)
                if event.get("request_id", request_id) != request_id:
                    continue
                if event.get("type") == "start":
                    await conn.send(cancel)  # The first one came before the line had begun.
                elif event.get("type") in ("end", "error"):
                    break
        except Exception as exc:  # noqa: BLE001 - a socket we cannot flush is a socket we replace
            logger.info("Wittify TTS socket dropped after a cancelled line: %r", exc)
            await self._close_quietly(conn)
            return
        finally:
            if self._draining is me:
                self._draining = None
        if self._conn is None:
            self._conn = conn
        else:
            await self._close_quietly(conn)


# The server's own, for every call that does not go through its caller's browser.
wittify = WittifyLink()
