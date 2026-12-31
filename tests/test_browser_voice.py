"""The voice by way of the visitor's browser, with the file the browser really runs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from alat import config, providers, realtime, recording, server
from alat.speechnorm import normalize

from .fake_wittify import TONE_HZ, FakeWittify

NODE = shutil.which("node")
_version = subprocess.run([NODE, "-p", "parseInt(process.versions.node)"], capture_output=True, text=True).stdout if NODE else ""
needs_node = pytest.mark.skipif(int(_version or 0) < 22, reason="needs Node 22 or later, for its WebSocket")

LINE = "السلام عليكم ورحمة الله وبركاته"


@contextlib.asynccontextmanager
async def page(receive):
    """A visitor's page: yields what the server sends it, `receive` gets what it sends back."""
    driver = str(Path(__file__).with_name("relay_driver.mjs"))
    node = await asyncio.create_subprocess_exec(NODE, driver, stdin=-1, stdout=-1, limit=2**24)

    async def pump():
        async for raw in node.stdout:
            receive(json.loads(raw))

    async def send(event):
        node.stdin.write(json.dumps(event).encode() + b"\n")
        await node.stdin.drain()

    reading = asyncio.create_task(pump())
    try:
        yield send
    finally:
        reading.cancel()
        node.stdin.close()
        await node.wait()


@pytest.fixture
def through(monkeypatch):
    """A call's own link through a page, to the service at `url`."""

    @contextlib.asynccontextmanager
    async def open_(url):
        monkeypatch.setattr(config, "WITTIFY_URL", url)
        async with page(lambda event: way.receive(event)) as send:
            way = providers.BrowserLink(send)
            link = providers.WittifyLink(way)
            yield link
            await link.aclose()

    return open_


async def say(link, text=LINE, on_audio=None):
    return await asyncio.wait_for(providers.synthesize(text, "raghad", on_audio, link), 10)


def seconds(text: str) -> float:
    return 0.03 * len(normalize(text))


def pitch(pcm: np.ndarray) -> float:
    return np.argmax(np.abs(np.fft.rfft(pcm))) * config.OUTPUT_SAMPLE_RATE / pcm.size


# ── one line after another ───────────────────────────────────────────────


@needs_node
async def test_a_line_keeps_its_length_and_pitch_and_arrives_as_it_is_made(through):
    async with FakeWittify() as wittify, through(wittify.url) as link:
        for text in (LINE, "حياك الله"):
            blocks: list[np.ndarray] = []

            async def hear(block):
                blocks.append(block)

            whole = await say(link, text, hear)
            assert len(blocks) > 1, "audio should arrive before the line is finished"
            assert np.array_equal(np.concatenate(blocks), whole)
            # Brought down to 16 kHz once: twice would leave a third of it.
            assert abs(whole.size / config.OUTPUT_SAMPLE_RATE - seconds(text)) < 0.01
            assert abs(pitch(whole) - TONE_HZ) < 5
            assert 7_500 < np.abs(whole[800:-800].astype(int)).max() < 8_500, "no clicks at the joins"
    assert wittify.connections == 1 and wittify.requests[0]["voice"] == "raghad"


@needs_node
async def test_an_interruption_cancels_and_none_of_it_reaches_the_next_line(through):
    async with FakeWittify(seconds_per_char=0.2, pace=0.01) as wittify, through(wittify.url) as link:
        heard = asyncio.Event()

        async def hear(_block):
            heard.set()

        speaking = asyncio.create_task(say(link, "جملة طويلة جداً يقاطعها الزائر", hear))
        await heard.wait()
        speaking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await speaking
        after = await say(link, "تفضل")
        assert abs(after.size / config.OUTPUT_SAMPLE_RATE - 0.8) < 0.01
    assert len(wittify.cancelled) == 1 and wittify.connections == 1


@needs_node
async def test_a_line_cancelled_before_it_begins_is_not_heard_either(through):
    async with FakeWittify(seconds_per_char=0.1, pace=0.005) as wittify, through(wittify.url) as link:
        await say(link, "أهلاً")
        speaking = asyncio.create_task(say(link, "جملة لم تبدأ بعد"))
        while len(link._browser._socket._inbox._getters) == 0:  # Asked for, nothing back yet.
            await asyncio.sleep(0)
        speaking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await speaking
        assert abs((await say(link, "تفضل")).size / config.OUTPUT_SAMPLE_RATE - 0.4) < 0.01


# ── when the line drops or never opens ───────────────────────────────────


@needs_node
async def test_a_dropped_line_is_opened_again_and_the_words_still_said(through):
    async with FakeWittify(drop_lines=[1]) as wittify, through(wittify.url) as link:
        assert abs((await say(link)).size / config.OUTPUT_SAMPLE_RATE - seconds(LINE)) < 0.01
    assert wittify.connections == 2


@needs_node
async def test_a_line_that_drops_between_two_answers_is_back_before_the_next(through, monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "CHECK_EVERY", 0.05)
    async with FakeWittify() as wittify, through(wittify.url) as link:
        keeper = asyncio.create_task(link.keep_connected())
        await say(link)
        wittify.hang_up()
        async with asyncio.timeout(5):
            while wittify.connections < 2 or not link.connected:
                await asyncio.sleep(0.01)
        assert (await say(link)).size
        keeper.cancel()
    assert wittify.connections == 2


@needs_node
@pytest.mark.parametrize("where", ["wrong key", "nobody there"])
async def test_a_refusal_is_explained_at_once_and_not_waited_for_again(through, monkeypatch, where):
    monkeypatch.setattr(providers.WittifyLink, "BROWSER_PAUSE", 0.05)
    async with FakeWittify(key="another") as wittify:
        async with through(wittify.url if where == "wrong key" else "ws://127.0.0.1:9/nobody") as link:
            with pytest.raises(providers.BrowserVoiceError, match="only inside Saudi Arabia"):
                await say(link)
            tried = link._browser._opened
            assert tried == 2
            started = time.monotonic()
            for _ in range(5):
                with pytest.raises(providers.BrowserVoiceError, match="only inside Saudi Arabia"):
                    await say(link)
            assert link._browser._opened == tried and time.monotonic() - started < 0.1
    # One visitor's browser says nothing about the server.
    assert providers.last_tts_error == ""


@needs_node
async def test_the_voice_comes_back_by_itself(through, monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "BROWSER_PAUSE", 0)
    monkeypatch.setattr(providers.WittifyLink, "CHECK_EVERY", 0.05)
    async with FakeWittify(key="another") as wittify, through(wittify.url) as link:
        with pytest.raises(providers.BrowserVoiceError):
            await say(link)
        keeper = asyncio.create_task(link.keep_connected())
        wittify.key = "test-key"
        async with asyncio.timeout(5):
            while not link.connected:
                await asyncio.sleep(0.01)
        assert (await say(link)).size
        keeper.cancel()


async def test_a_page_that_never_answers_is_given_up_on_within_the_limit(monkeypatch):
    assert providers.WittifyLink.OPEN_TIMEOUT <= 6 and providers.WittifyLink.BROWSER_RECV_TIMEOUT <= 6
    monkeypatch.setattr(providers.WittifyLink, "OPEN_TIMEOUT", 0.1)

    async def ignored(_event):
        pass

    link = providers.WittifyLink(providers.BrowserLink(ignored))
    keeper = asyncio.create_task(link.keep_connected())
    started = time.monotonic()
    for _ in range(4):  # Waited for once, by whichever comes first.
        with pytest.raises(providers.BrowserVoiceError):
            await say(link)
    assert time.monotonic() - started < 0.3
    keeper.cancel()


@needs_node
async def test_a_service_that_opens_and_then_says_nothing_is_given_up_on_too(through, monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "BROWSER_RECV_TIMEOUT", 0.2)
    async with FakeWittify(silent=True) as wittify, through(wittify.url) as link:
        with pytest.raises(providers.BrowserVoiceError, match="went quiet"):
            await say(link)
        started = time.monotonic()
        with pytest.raises(providers.BrowserVoiceError, match="went quiet"):
            await say(link)
        assert time.monotonic() - started < 0.1


# ── a whole call ─────────────────────────────────────────────────────────


class Line:
    """The call's own socket, with a page at the other end."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.out: list[dict] = []
        self.to_page = None

    async def send_text(self, raw: str) -> None:
        event = json.loads(raw)
        self.out.append(event)
        if self.to_page and event["type"].startswith("wittify."):
            await self.to_page(event)

    async def receive_text(self) -> str:
        event = await self.inbox.get()
        if event is None:
            raise realtime.WebSocketDisconnect(1000)
        return json.dumps(event)

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.out if event["type"] == kind]

    async def until(self, kind: str, count: int = 1) -> None:
        async with asyncio.timeout(10):
            while len(self.of(kind)) < count:
                await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def a_call(by_browser=True):
    line = Line()
    async with page(line.inbox.put_nowait) as line.to_page:
        session = realtime.RealtimeSession(line, by_browser=by_browser)  # type: ignore[arg-type]
        running = asyncio.create_task(session.run())
        yield line, session
        line.inbox.put_nowait(None)
        await asyncio.wait_for(running, 10)


@needs_node
async def test_two_calls_have_a_link_each_and_the_servers_is_never_opened(monkeypatch):
    async def never(*_args, **_kwargs):
        raise AssertionError("the server dialled Wittify itself")

    monkeypatch.setattr(providers, "_ws_connect", never)
    async with FakeWittify() as wittify:
        monkeypatch.setattr(config, "WITTIFY_URL", wittify.url)
        async with a_call() as (one, first), a_call() as (two, second):
            for line in (one, two):
                line.inbox.put_nowait({"type": "response.create"})
            for line in (one, two):
                await line.until("response.done")
                assert line.of("response.output_audio.delta") and not line.of("error")
                assert len(line.of("wittify.open")) == 1
            assert first._link is not second._link and providers.wittify not in (first._link, second._link)
    assert wittify.connections == 2


@needs_node
async def test_a_call_through_the_browser_records_both_sides(monkeypatch):
    monkeypatch.setattr(config, "RECORDING_ENABLED", True)
    monkeypatch.setattr(config, "RECORDING_SUMMARY", False)

    async def answer(_messages, **_):
        yield {"text": "آلات شركة سعودية."}

    monkeypatch.setattr(providers, "stream_chat", answer)
    async with FakeWittify(seconds_per_char=0.01) as wittify:
        monkeypatch.setattr(config, "WITTIFY_URL", wittify.url)
        async with a_call() as (line, _session):
            line.inbox.put_nowait({"type": "response.create"})
            await line.until("response.done")
            noise = (np.random.default_rng(0).integers(-900, 900, 8000)).astype("<i2").tobytes()
            line.inbox.put_nowait({"type": "input_audio_buffer.append", "audio": providers.base64.b64encode(noise).decode()})
            line.inbox.put_nowait({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "وش هي آلات؟"}]}})
            line.inbox.put_nowait({"type": "response.create"})
            await line.until("response.done", 2)
    [kept] = recording.records()
    assert kept["turns"][-1]["question"] == "وش هي آلات؟"
    with wave.open(str(Path(config.RECORDINGS_DIR) / f"{kept['id']}.wav")) as f:
        sound = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2)
    visitor, assistant = np.abs(sound.astype(int)).max(axis=0)
    assert visitor > 500 and assistant > 7_000


async def test_without_a_voice_the_answers_still_come_and_the_page_is_told_why(monkeypatch):
    monkeypatch.setattr(providers.WittifyLink, "OPEN_TIMEOUT", 0.1)

    async def answer(_messages, **_):
        yield {"text": "Alat makes machines. "}
        yield {"text": "It is a PIF company."}

    monkeypatch.setattr(providers, "stream_chat", answer)
    line = Line()  # Nobody holds the other end: an old page, or one that cannot connect.
    running = asyncio.create_task(realtime.RealtimeSession(line, by_browser=True).run())  # type: ignore[arg-type]
    line.inbox.put_nowait({"type": "response.create"})
    await line.until("response.done")
    for turn, text in enumerate(("What does Alat do?", "say that again"), start=2):
        line.inbox.put_nowait({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}})
        line.inbox.put_nowait({"type": "response.create"})
        await line.until("response.done", turn)
    line.inbox.put_nowait(None)
    await running
    said = [event["transcript"] for event in line.of("response.output_audio_transcript.done")]
    assert said[-2:] == ["Alat makes machines. It is a PIF company."] * 2
    errors = [event["error"] for event in line.of("error")]
    assert errors and {(e["code"], e["reason"]) for e in errors} == {("tts_error", "browser")}


# ── who is given the key ─────────────────────────────────────────────────

SECRET = "the-voice-key"


@pytest.fixture
def key_wanted(monkeypatch):
    """WITTIFY_VIA=browser, and whether a caller of the real server is sent the key."""
    monkeypatch.setattr(config, "WITTIFY_VIA", "browser")
    monkeypatch.setattr(config, "WITTIFY_BROWSER_API_KEY", SECRET)

    async def refused(*_args, **_kwargs):
        raise OSError("no server connection in this test")

    monkeypatch.setattr(providers, "_ws_connect", refused)
    monkeypatch.setattr(providers.WittifyLink, "OPEN_TIMEOUT", 0.1)

    def given(guest: TestClient) -> bool:
        with guest.websocket_connect("/v1/realtime") as line:
            line.send_json({"type": "response.create"})
            seen = []
            while not seen or seen[-1]["type"] != "response.done":
                seen.append(line.receive_json())
        assert any(event["type"] == "wittify.open" for event in seen) == (SECRET in json.dumps(seen))
        return SECRET in json.dumps(seen)

    return given


def visitor() -> TestClient:
    return TestClient(server.app, client=("203.0.113.9", 5000))


def test_the_key_goes_only_to_a_caller_who_signed_in(monkeypatch, key_wanted):
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    guest = visitor()
    assert guest.post("/api/login", json={"passcode": "right"}).status_code == 200
    assert key_wanted(guest)
    # Opening the calls to the public does not open the key to it.
    monkeypatch.setattr(config, "PUBLIC_CALLS", True)
    assert not key_wanted(visitor())


def test_without_a_passcode_no_browser_is_given_the_key(key_wanted):
    assert not config.voice_by_browser()
    assert not key_wanted(visitor())


def test_the_key_is_in_no_page_and_in_no_answer(monkeypatch, key_wanted, caplog):
    caplog.set_level("DEBUG")
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    guest = visitor()
    guest.post("/api/login", json={"passcode": "right"})
    assert key_wanted(guest)
    for path in ("/", "/dashboard", "/healthz", "/api/config", "/api/dashboard/calls", "/widget.js"):
        assert SECRET not in guest.get(path).text
    assert guest.get("/healthz").json()["voice"] == "browser"
    ours = [record.getMessage() for record in caplog.records if record.name.startswith("alat")]
    assert ours and SECRET not in " ".join(ours)


@pytest.mark.parametrize("via, dials", [("browser", False), ("server", True)])
def test_starting_up_waits_for_no_voice_in_browser_mode(monkeypatch, via, dials):
    asked = []

    async def connect(*_args, **_kwargs):
        asked.append(1)
        raise OSError("unreachable")

    monkeypatch.setattr(providers, "_ws_connect", connect)
    monkeypatch.setattr(providers, "wittify", providers.WittifyLink())
    monkeypatch.setattr(config, "WITTIFY_VIA", via)
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    monkeypatch.setattr(config, "WITTIFY_TTS_API_KEY", "" if via == "browser" else "test-key")
    with TestClient(server.app) as guest:
        assert guest.get("/healthz").status_code in (200, 503)  # 503: the page is not built here.
        guest.post("/api/login", json={"passcode": "right"})
        assert guest.get("/api/config").json()["missing_keys"] == []
    assert bool(asked) == dials
