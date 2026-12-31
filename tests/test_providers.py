"""The streaming synthesiser, with the network faked.

Wittify keeps a socket open and answers each line with `start`, raw PCM
frames and `end`, which ends up as PCM16 at the browser's rate.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response
from websockets.protocol import State

from alat import config, providers

# ── config ───────────────────────────────────────────────────────────────


def test_every_voice_is_wittifys_and_has_a_persona():
    assert config.TTS_VOICES == config.WITTIFY_TTS_VOICES
    assert set(config.PERSONAS) == set(config.TTS_VOICES)
    assert config.persona("jawaher") == ("جواهر", "f")
    assert config.persona("rakan", "en") == ("Rakan", "m")
    # Announced by the service, but its voice does not match its male name.
    assert "yazeed" not in config.TTS_VOICES


async def test_a_detailed_answer_is_given_more_thought(monkeypatch):
    asked = []

    async def once(route, messages, temperature, max_tokens, effort):
        asked.append((max_tokens, effort))
        yield {"text": "ok"}

    monkeypatch.setattr(providers, "_stream_once", once)
    assert [e async for e in providers.stream_chat([], effort="medium", max_tokens=9)] and asked == [(9, "medium")]


def _two_routes(monkeypatch, replies):
    """Two routes, and what each request in turn does: words, "" for none, a wait or an error."""
    asked, replies = [], iter(replies)

    async def once(route, messages, temperature, max_tokens, effort):
        asked.append((route.name, effort))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, float):
            await asyncio.sleep(reply)
        elif reply:
            yield {"text": reply}

    monkeypatch.setattr(providers, "_stream_once", once)
    monkeypatch.setattr(providers, "_benched", {})
    monkeypatch.setattr(config, "LLM_THINK_TIMEOUT", 0.05)
    monkeypatch.setattr(config, "llm_routes", lambda: [config.LlmRoute(n, "", "gpt-oss", "k") for n in ("main", "backup")])
    return asked


@pytest.mark.parametrize("silent", ["", 5.0])
async def test_a_model_lost_in_thought_is_asked_again_for_a_quick_answer(monkeypatch, silent):
    asked = _two_routes(monkeypatch, [silent, "ok"])
    assert [e async for e in providers.stream_chat([], effort="medium")] == [{"text": "ok"}]
    assert asked == [("main", "medium"), ("main", "")]


async def test_only_the_main_route_is_given_more_thought(monkeypatch):
    refused = providers._RouteFailed("HTTP 429", bench=20)
    asked = _two_routes(monkeypatch, [refused, "ok", "ok"])
    assert [e async for e in providers.stream_chat([], effort="medium")] == [{"text": "ok"}]
    assert asked == [("main", "medium"), ("backup", "")]
    # Still resting when the next question comes: no time is lost on it.
    assert [e async for e in providers.stream_chat([], effort="medium")] == [{"text": "ok"}]
    assert asked[2:] == [("backup", "")]


def test_a_voice_setting_is_understood_however_mohammed_is_spelt():
    for name in ("muhammad", "Mohammad", " mohamed ", "محمد", "mohammed"):
        assert config.voice_named(name) == "mohammed"
    assert config.voice_named("muhannad") == "muhannad"  # Another voice, one letter away.
    assert config.voice_named("nobody") == ""


def test_an_unknown_voice_gets_the_defaults_persona():
    assert config.DEFAULT_TTS_VOICE == "danah"
    for voice in ("", "nobody"):
        assert config.persona(voice) == ("دانة", "f")


# ── a fake socket ────────────────────────────────────────────────────────


def closed(code: int = 1001, reason: str = "going away") -> ConnectionClosed:
    return ConnectionClosed(Close(code, reason), None)


class FakeSocket:
    """Stands in for the streaming service: scripted replies, every message kept."""

    def __init__(self, reply=None, *, ready=True, fail_send=False):
        self.sent: list[dict] = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.closed = False
        self.state = State.OPEN
        self.fail_send = fail_send
        self.reply = reply or self.default_reply
        if ready:
            self.inbox.put_nowait(
                json.dumps({"type": "ready", "sample_rate": 48_000, "voices": list(config.WITTIFY_TTS_VOICES)})
            )

    @staticmethod
    def default_reply(request: dict):
        rid = request["request_id"]
        yield json.dumps({"type": "start", "request_id": rid, "sample_rate": 48_000})
        # 0.1 s of audio at 48 kHz, in two frames, odd split on purpose.
        tone = (np.sin(np.arange(4800) / 10) * 1000).astype(np.int16).tobytes()
        yield tone[:3001]
        yield tone[3001:]
        yield json.dumps({"type": "end", "request_id": rid, "audio_seconds": 0.1, "cancelled": False})

    async def send(self, raw: str) -> None:
        if self.closed or self.fail_send:
            raise closed()
        message = json.loads(raw)
        self.sent.append(message)
        if message["type"] == "synthesize":
            for item in self.reply(message):
                self.inbox.put_nowait(item)
        elif message["type"] == "cancel":
            self.inbox.put_nowait(
                json.dumps({"type": "end", "request_id": message["request_id"], "cancelled": True})
            )

    async def recv(self):
        if self.closed:
            raise closed()
        item = await self.inbox.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True

    def requests(self) -> list[dict]:
        return [m for m in self.sent if m["type"] == "synthesize"]


@pytest.fixture
def link(monkeypatch):
    """A fresh link with a key, and a hook to script the sockets it opens."""
    monkeypatch.setattr(config, "WITTIFY_TTS_API_KEY", "wtts_test")
    fresh = providers.WittifyLink()
    monkeypatch.setattr(providers, "wittify", fresh)
    sockets: list[FakeSocket] = []
    factories: list = []

    async def connect(url, **kwargs):
        assert url == config.WITTIFY_TTS_URL
        assert kwargs["additional_headers"] == {"X-API-Key": "wtts_test"}
        make = factories.pop(0) if factories else FakeSocket
        sock = make()
        sockets.append(sock)
        return sock

    monkeypatch.setattr(providers, "_ws_connect", connect)
    fresh.sockets = sockets  # type: ignore[attr-defined]
    fresh.factories = factories  # type: ignore[attr-defined]
    return fresh


# ── Wittify ──────────────────────────────────────────────────────────────


async def test_streaming_voices_are_spoken_over_one_socket(link):
    pcm = await providers.synthesize("المبلغ 25 ريال", "raghad")

    assert pcm.dtype == np.int16
    # 0.1 s at 48 kHz comes back as 0.1 s at the browser's 16 kHz.
    assert pcm.size == config.OUTPUT_SAMPLE_RATE // 10
    [sock] = link.sockets
    [request] = sock.requests()
    assert request["voice"] == "raghad"
    assert request["request_id"]
    assert request["normalize"] is False
    assert request["dialect"] == "najdi"
    # Digits were already turned into words before the text left the process.
    assert "25" not in request["text"] and "خمسة وعشرين" in request["text"]

    await providers.synthesize("شكراً", "rakan")
    assert len(link.sockets) == 1, "the second line rides the same socket"
    assert [r["voice"] for r in sock.requests()] == ["raghad", "rakan"]
    assert len({r["request_id"] for r in sock.requests()}) == 2


async def test_audio_is_handed_on_before_the_line_is_finished(link):
    """The first block must not wait for the rest of the line to be generated."""
    gate = asyncio.Event()
    tone = (np.sin(np.arange(9600) / 20) * 8000).astype(np.int16)

    class Slow(FakeSocket):
        async def recv(self):
            item = await super().recv()
            if isinstance(item, str) and json.loads(item)["type"] == "end":
                await gate.wait()
            return item

    def reply(request):
        rid = request["request_id"]
        yield json.dumps({"type": "start", "request_id": rid, "sample_rate": 48_000})
        raw = tone.tobytes()
        for at in range(0, len(raw), 1999):  # odd, so samples straddle frames
            yield raw[at : at + 1999]
        yield json.dumps({"type": "end", "request_id": rid})

    link.factories.append(lambda: Slow(reply))
    blocks: list[np.ndarray] = []

    async def on_audio(block):
        blocks.append(block)
        if sum(b.size for b in blocks) >= 3200:
            gate.set()

    whole = await asyncio.wait_for(providers.synthesize("Hello there", "raghad", on_audio), 5)
    streamed = np.concatenate(blocks)
    assert len(blocks) > 2
    assert streamed.size == whole.size == 3200
    # The same sound, a filter's delay apart: no clicks where blocks join.
    delay = providers._Decimator.TAPS // 2 // 3
    assert np.abs(streamed[delay + 40 : 3000].astype(int) - whole[40 : 3000 - delay]).max() < 200


async def test_a_line_already_being_heard_is_not_started_again(link):
    def dies(request):
        yield json.dumps({"type": "start", "request_id": request["request_id"], "sample_rate": 48_000})
        yield b"\x01\x00" * 4800
        yield closed()

    link.factories.append(lambda: FakeSocket(dies))
    heard = []

    async def on_audio(block):
        heard.append(block)

    with pytest.raises(RuntimeError, match="connection lost"):
        await providers.synthesize("مرحبا", "raghad", on_audio)
    assert heard and len(link.sockets) == 1


async def test_an_outage_costs_one_wait_not_one_per_line(link):
    def down():
        raise OSError("no route")

    link.factories.extend([down, down])
    for _ in range(3):
        with pytest.raises(RuntimeError, match="unreachable"):
            await providers.synthesize("مرحبا", "raghad")
    assert len(link.factories) == 1, "only the first line dialled"
    link._down_until = 0.0
    link.factories.clear()
    assert (await providers.synthesize("مرحبا", "raghad")).size > 0


async def test_a_retired_voice_is_spoken_in_the_default_one(link):
    """An Orpheus voice left in a browser or an old .env is not sent on to a
    service that has never heard of it."""
    pcm = await providers.synthesize("مرحبا", "noura")
    assert pcm.size == config.OUTPUT_SAMPLE_RATE // 10
    [request] = link.sockets[0].requests()
    assert request["voice"] == config.TTS_VOICE == "danah"


async def test_a_socket_the_server_closed_while_idle_is_reopened_once(link):
    link.factories.append(lambda: FakeSocket(fail_send=True))

    pcm = await providers.synthesize("مرحبا", "jawaher")
    assert pcm.size > 0
    assert len(link.sockets) == 2
    await asyncio.sleep(0)  # the close is left to run on its own
    assert link.sockets[0].closed
    assert link.sockets[1].requests()[0]["voice"] == "jawaher"


async def test_a_socket_that_keeps_closing_is_an_error(link):
    link.factories.extend([lambda: FakeSocket(fail_send=True)] * 2)
    with pytest.raises(RuntimeError, match="connection lost"):
        await providers.synthesize("مرحبا", "jawaher")
    assert not link.connected


async def test_the_service_error_is_raised_and_the_socket_kept(link):
    lines: list[dict] = []

    def reply(request):
        lines.append(request)
        if len(lines) == 1:
            yield json.dumps({"type": "error", "request_id": request["request_id"],
                              "code": "unknown_voice", "message": "voice isn't valid"})
        else:
            yield from FakeSocket.default_reply(request)

    link.factories.append(lambda: FakeSocket(reply))
    with pytest.raises(RuntimeError, match="unknown_voice"):
        await providers.synthesize("مرحبا", "mohammed")
    # The line failed; the socket did not.
    assert link.connected
    pcm = await providers.synthesize("مرحبا", "mohammed")
    assert pcm.size > 0
    assert len(link.sockets) == 1


async def test_a_stalled_stream_is_given_up_on_and_the_socket_replaced(link, monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "RECV_TIMEOUT", 0.05)

    def stalls(request):
        yield json.dumps({"type": "start", "request_id": request["request_id"]})

    link.factories.append(lambda: FakeSocket(stalls))
    with pytest.raises(RuntimeError, match="went quiet"):
        await providers.synthesize("مرحبا", "raghad")
    assert not link.connected
    await asyncio.sleep(0)  # the close is left to run on its own
    assert link.sockets[0].closed


async def test_a_refused_key_says_so(link):
    def refused():
        sock = FakeSocket(ready=False)
        sock.inbox.put_nowait(closed(1008, "unauthorized"))
        return sock

    link.factories.append(refused)
    with pytest.raises(RuntimeError, match="key was refused"):
        await providers.synthesize("مرحبا", "raghad")
    assert not link.connected


async def test_a_missing_key_is_a_clear_error(link, monkeypatch):
    monkeypatch.setattr(config, "WITTIFY_TTS_API_KEY", "")
    with pytest.raises(RuntimeError, match="WITTIFY_TTS_API_KEY"):
        await providers.synthesize("مرحبا", "raghad")
    assert link.sockets == []


async def test_a_barge_in_cancels_the_line_and_keeps_the_socket(link):
    """Cut short mid-line, the link tells the service to stop and flushes the
    rest, so the next line finds the same socket idle."""
    started = asyncio.Event()

    def slow_reply(request):
        if started.is_set():
            yield from FakeSocket.default_reply(request)
            return
        started.set()
        yield json.dumps({"type": "start", "request_id": request["request_id"]})
        yield b"\x00\x00" * 480
        # ... and then nothing: generation is still running when the visitor interrupts.

    link.factories.append(lambda: FakeSocket(slow_reply))
    task = asyncio.create_task(providers.synthesize("جملة طويلة جداً", "raghad"))
    await started.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [sock] = link.sockets
    [request] = sock.requests()
    cancels = [m for m in sock.sent if m["type"] == "cancel"]
    assert cancels == [{"type": "cancel", "request_id": request["request_id"]}]

    pcm = await providers.synthesize("التالية", "raghad")
    assert pcm.size > 0
    assert len(link.sockets) == 1, "the flushed socket was reused"
    assert sock.requests()[-1]["text"] == "التالية"


async def test_two_lines_at_once_are_spoken_one_after_the_other(link):
    """The service runs one synthesis per socket; the frames carry no id, so
    the link must never interleave two lines on it."""
    order: list[str] = []

    def reply(request):
        order.append("in:" + request["text"])
        yield from FakeSocket.default_reply(request)

    link.factories.append(lambda: FakeSocket(reply))
    a, b = await asyncio.gather(
        providers.synthesize("أولاً", "raghad"), providers.synthesize("ثانياً", "rakan")
    )
    assert a.size == b.size == config.OUTPUT_SAMPLE_RATE // 10
    assert len(link.sockets) == 1
    assert order == ["in:أولاً", "in:ثانياً"]


async def test_shutdown_closes_the_socket(link):
    await providers.synthesize("مرحبا", "raghad")
    [sock] = link.sockets
    await providers.aclose()
    assert sock.closed
    assert not link.connected


def refused(body: bytes = b""):
    raise InvalidStatus(Response(403, "Forbidden", Headers(), body))


async def test_a_region_wittify_does_not_serve_is_not_blamed_on_the_key(link):
    link.factories.append(lambda: refused(b"Service Unavailable in Your Region"))
    with pytest.raises(RuntimeError, match="key is not the problem: set WITTIFY_VIA=browser"):
        await providers.synthesize("مرحبا", "raghad")


async def test_a_socket_that_drops_while_idle_is_reopened_before_it_is_needed(link, monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "CHECK_EVERY", 0.01)
    await providers.synthesize("مرحبا", "raghad")
    keeper = asyncio.create_task(link.keep_connected())
    await asyncio.sleep(0.05)
    assert len(link.sockets) == 1, "a healthy socket is left alone"

    link.factories.extend([refused] * 2)  # It is turned away at first, and keeps at it.
    link.sockets[0].closed, link.sockets[0].state = True, State.CLOSED
    async with asyncio.timeout(2):
        while len(link.sockets) < 2:
            await asyncio.sleep(0.01)
    assert (await providers.synthesize("مرحبا", "raghad")).size > 0
    assert len(link.sockets) == 2
    keeper.cancel()


async def test_a_refused_key_is_named_and_remembered_until_a_line_is_spoken(link):
    link.factories.append(refused)
    with pytest.raises(RuntimeError, match=r"refused the key \(HTTP 403\)"):
        await providers.synthesize("مرحبا", "raghad")
    assert "refused the key (HTTP 403)" in providers.last_tts_error

    # A refusal is quick, so the next line asks again, and being spoken clears it.
    assert (await providers.synthesize("مرحبا", "raghad")).size > 0
    assert providers.last_tts_error == ""


# ── the language model's routes ──────────────────────────────────────────


@pytest.fixture
def llm(monkeypatch):
    """Scripted answers by host; every request kept."""
    import httpx

    seen: list[str] = []
    answers: dict[str, object] = {}

    async def handler(request):
        host = request.url.host
        model = json.loads(request.content)["model"]
        seen.append(model)
        answer = answers.get(model, "ok")
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "no"}})
        if answer is None:
            await asyncio.sleep(5)
        lines = [json.dumps({"choices": [{"delta": {"reasoning": "hmm"}}]})]
        lines += [json.dumps({"choices": [{"delta": {"content": word}}]}) for word in str(answer).split("|")]
        assert host
        return httpx.Response(200, text="".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"]))

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return seen, answers


async def _ask() -> str:
    return "".join([e["text"] async for e in providers.stream_chat([{"role": "user", "content": "hi"}])])


async def test_groq_answers_first_and_its_reasoning_is_not_spoken(llm):
    seen, answers = llm
    answers[config.GROQ_LLM_MODEL] = "\n|Hello|, there"
    assert await _ask() == "Hello, there"
    assert seen == [config.GROQ_LLM_MODEL]


async def test_without_a_groq_key_nabeh_answers(llm, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert await _ask() == "ok"
    assert llm[0] == [config.NABEH_LLM_MODEL]


async def test_a_refused_key_hands_over_and_is_left_alone_for_a_while(llm):
    seen, answers = llm
    answers[config.GROQ_LLM_MODEL] = 401
    assert await _ask() == "ok"
    assert await _ask() == "ok"
    assert seen == [config.GROQ_LLM_MODEL, config.NABEH_LLM_MODEL, config.NABEH_LLM_MODEL]


async def test_a_silent_route_is_given_up_on(llm, monkeypatch):
    monkeypatch.setattr(config, "LLM_FIRST_TOKEN_TIMEOUT", 0.05)
    llm[1][config.GROQ_LLM_MODEL] = None
    assert await _ask() == "ok"


async def test_when_every_route_fails_it_says_so(llm):
    for model in (config.GROQ_LLM_MODEL, config.NABEH_LLM_MODEL, config.NABEH_LLM_FALLBACK):
        llm[1][model] = 503
    with pytest.raises(RuntimeError, match="No language model answered"):
        await _ask()
