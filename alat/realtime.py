"""OpenAI Realtime (GA) WebSocket session for Alat's website assistant.

Implements the subset of the protocol that `web/src/voice/s2s-ws-client.js`
speaks:

  in   session.update · input_audio_buffer.append · conversation.item.create ·
       response.create
  out  session.created · session.updated · input_audio_buffer.speech_started ·
       input_audio_buffer.speech_stopped ·
       conversation.item.input_audio_transcription.completed ·
       response.created · response.output_audio_transcript.delta/.done ·
       response.output_audio.delta · response.done · error
       alat.card.show     (extension: put a page of alat.com on screen)
       alat.call.ended    (extension: the assistant said goodbye)
  both wittify.*          (extension: the visitor's page holds the connection to
                          the voice service, see providers.BrowserLink)

The visitor starts the conversation, in Arabic or English
(`session.update.language`), and may speak or type. The first
`response.create` is answered with the scripted opening; everything after it
is a conversation the model holds from the facts file.

A turn runs as its own task so a barge-in can cancel it mid-sentence.
Audio leaves as PCM16 mono at 16 kHz, which is what the client's playback
worklet is configured for.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from alat import agent, config, knowledge, providers, recording, repair, script
from alat.vad import TurnDetector

logger = logging.getLogger(__name__)

# One audio delta per ~200 ms of speech: small enough that cancelling a turn
# stops the stream promptly, large enough to keep frame overhead negligible.
AUDIO_DELTA_SAMPLES = config.OUTPUT_SAMPLE_RATE // 5

# What the model sees of the conversation: all of it, for any real visit. Sixty
# exchanges are more than fit in MAX_CALL_MINUTES, and turns are short next to
# the facts; the cap is there for a script that never stops typing.
MAX_HISTORY_MESSAGES = 120
MAX_TYPED_CHARS = 600

# Conversations whose line was lost, by session id, so a visitor who starts
# again is not a stranger. In memory, for a few minutes, and handed out once.
# The browser is given an id and never supplies the words itself: a history
# it could write would be a way to put words in the assistant's mouth.
RESUME_SECONDS = 600
MAX_LOST_CALLS = 50
_lost: dict[str, tuple[float, list[dict[str, Any]], str]] = {}
# The browser often knows first: it can be back before the server has noticed
# that the old line is dead.
_open: dict[str, RealtimeSession] = {}
_HUNG_UP = {1000, 1001}  # The visitor ended it, or left the page.


def _take_lost(session_id: str) -> tuple[list[dict[str, Any]], str]:
    """The history and last answer of a lost conversation, which is then forgotten."""
    if session_id in _open:
        old = _open.pop(session_id)
        return list(old.history), old._last_answer
    now = time.monotonic()
    for key in [k for k, (at, *_) in _lost.items() if now - at > RESUME_SECONDS]:
        del _lost[key]
    _, history, last_answer = _lost.pop(session_id, (0.0, [], ""))
    return history, last_answer


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class RealtimeSession:
    def __init__(self, websocket: WebSocket, resume: str = "", *, by_browser: bool = False) -> None:
        """`by_browser`: speak through a connection the visitor's page makes to
        Wittify. It is handed the key, so only for one who has signed in."""
        self.ws = websocket
        self.id = _id("sess")
        self.detector = TurnDetector()

        self.voice = config.TTS_VOICE
        # This call's own way to the voice service; None is the server's.
        self._browser = providers.BrowserLink(self.send) if by_browser else None
        self._link = providers.WittifyLink(self._browser) if by_browser else None
        # The page's language: what the fixed lines are spoken in. It follows
        # the visitor once they have spoken.
        self.language = config.DEFAULT_LANGUAGE
        self.history, last_answer = _take_lost(resume)
        self._resumed = bool(self.history)

        self._turn: asyncio.Task | None = None
        self._previous_turn: asyncio.Task | None = None
        self._active_response_id = ""
        self._send_lock = asyncio.Lock()
        self._closed = False
        # True between speech_started and the moment we know what was said.
        # While set, generated audio is withheld rather than talked over the
        # visitor; the turn itself keeps running in case the noise was not speech.
        self._user_speaking = False
        # Speech fragments awaiting the continuation window: (stt_task, seconds).
        self._fragments: list[tuple[asyncio.Task, float]] = []
        self._pending_item_id = ""
        self._grace: asyncio.Task | None = None
        # The previous line, kept so "عيد" can be served from it rather than
        # re-running the model.
        self._last_answer = last_answer
        self._last_answer_audio: np.ndarray | None = None
        self._last_interrupted = False
        # When the browser will have played everything sent so far, on the
        # monotonic clock. Speech is generated faster than it is heard.
        self._plays_until = 0.0
        # When the visitor finished asking, until the first sound of the reply.
        self._asked_at = 0.0
        self._recorded_question = ""
        # What the reply in progress has said so far, for the record of a reply
        # that is cut short.
        self._partial = ""
        # A typed message waiting for its response.create.
        self._typed = ""
        self._greeted = False
        self._ended = False
        self.recorder = recording.start(self.id, voice=self.voice)

    # ── transport ────────────────────────────────────────────────────────

    async def send(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        event.setdefault("event_id", _id("event"))
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(event, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                self._closed = True

    async def send_error(self, message: str, code: str = "server_error", reason: str = "") -> None:
        logger.warning("session %s error: %s", self.id, message)
        error = {"type": code, "code": code, "message": message, "reason": reason}
        await self.send({"type": "error", "error": error})

    async def _send_voice_error(self, exc: Exception) -> None:
        await self.send_error(f"Speech synthesis failed: {exc}", "tts_error", getattr(exc, "reason", ""))

    # ── lifecycle ────────────────────────────────────────────────────────

    async def run(self) -> None:
        await self.send(
            {
                "type": "session.created",
                "session": {
                    "id": self.id,
                    "type": "realtime",
                    "resumed": self._resumed,
                    "model": config.llm_routes()[0].model if config.llm_routes() else "",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": config.INPUT_SAMPLE_RATE},
                            "turn_detection": {"type": "server_vad"},
                        },
                        "output": {
                            "format": {"type": "audio/pcm", "rate": config.OUTPUT_SAMPLE_RATE},
                            "voice": self.voice,
                        },
                    },
                },
            }
        )

        # Opened while the page is still settling in, so the greeting need not wait.
        voice = asyncio.create_task(self._link.keep_connected()) if self._link else None
        lost = False
        _open[self.id] = self
        try:
            async with asyncio.timeout(config.MAX_CALL_MINUTES * 60):
                await self._receive()
        except TimeoutError:
            logger.info("session %s reached the %g minute limit", self.id, config.MAX_CALL_MINUTES)
            await self.send({"type": "alat.call.ended", "reason": "time_limit", "drain_ms": 0})
        except WebSocketDisconnect as gone:
            logger.info("session %s disconnected (%s)", self.id, gone.code)
            lost = gone.code not in _HUNG_UP and not self._ended
        finally:
            self._closed = True
            await self._cancel_turn()
            if self._link is not None:
                voice.cancel()
                await self._link.aclose()
            # After the turn is stopped, which records what it had said.
            taken = _open.pop(self.id, None) is None  # Already picked up.
            if lost and not taken and any(message["role"] == "user" for message in self.history):
                _lost[self.id] = (time.monotonic(), self.history, self._last_answer)
                while len(_lost) > MAX_LOST_CALLS:
                    del _lost[next(iter(_lost))]
            if self.recorder is not None:
                await self.recorder.close()

    async def _receive(self) -> None:
        while True:
            raw = await self.ws.receive_text()
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                event = None
            if not isinstance(event, dict):
                await self.send_error("Malformed JSON", "invalid_request_error")
                continue
            await self._dispatch(event)

    async def _dispatch(self, event: dict[str, Any]) -> None:
        kind = event.get("type")

        if kind == "input_audio_buffer.append":
            await self._on_audio(event.get("audio") or "")
        elif isinstance(kind, str) and kind.startswith("wittify."):
            if self._browser is not None:
                self._browser.receive(event)
        elif kind == "session.update":
            await self._on_session_update(event.get("session") or {})
        elif kind == "conversation.item.create":
            await self._on_item_create(event.get("item") or {})
        elif kind == "response.create":
            await self._on_response_create(event.get("response") or {})
        elif kind in {"input_audio_buffer.commit", "input_audio_buffer.clear", "response.cancel"}:
            if kind == "response.cancel":
                await self._cancel_turn(status="cancelled")
        else:
            logger.debug("session %s ignoring %s", self.id, kind)

    # ── inbound handlers ─────────────────────────────────────────────────

    async def _on_session_update(self, session: dict[str, Any]) -> None:
        # `instructions` from the client are deliberately ignored: the prompt
        # is built here, and a free-text override is exactly the thing that
        # would let the assistant be talked out of its scope.
        voice = ((session.get("audio") or {}).get("output") or {}).get("voice")
        if isinstance(voice, str) and voice:
            if voice.lower() in config.TTS_VOICES:
                self.voice = voice.lower()
                if self.recorder is not None:
                    self.recorder.voice = self.voice
            else:
                logger.warning("Client asked for unsupported voice %r; staying on %r", voice, self.voice)
        language = session.get("language")
        if language in config.LANGUAGES:
            self.language = language
        logger.info("session %s configured: voice=%s language=%s", self.id, self.voice, self.language)
        name, _ = config.persona(self.voice, self.language)
        await self.send(
            {
                "type": "session.updated",
                "session": {
                    "id": self.id,
                    "type": "realtime",
                    "agent": {"name": name},
                    "language": self.language,
                },
            }
        )

    async def _on_audio(self, b64: str) -> None:
        if not b64:
            return
        try:
            pcm = base64.b64decode(b64)
        except (ValueError, TypeError):
            await self.send_error("Invalid base64 audio", "invalid_request_error")
            return

        if self.recorder is not None:
            self.recorder.add_caller(pcm)

        for event in self.detector.push(pcm):
            if event["type"] == "speech_started":
                await self._on_speech_started(event)
            else:
                await self._on_speech_stopped(event)

    async def _on_speech_started(self, event: dict) -> None:
        # Keep one item id for a whole thought, so fragments separated by a
        # breath group into a single message in the UI.
        if not self._pending_item_id:
            self._pending_item_id = _id("item")
        await self.send(
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": self._pending_item_id,
                "audio_start_ms": event["audio_start_ms"],
            }
        )
        # Go quiet immediately so the agent is not talking over the visitor,
        # but do NOT kill the turn yet. The VAD also fires on coughs and stray
        # noise, and the transcriber answers those with a confident-looking
        # hallucination; cancelling here would let that scrap discard a real
        # reply that is already being spoken. The turn is cancelled in
        # `_audio_turn`, once we know actual words were said.
        self._user_speaking = True
        self._playback_dropped()

        # More speech: the previous fragment was not the end of the thought.
        self._cancel_grace()

    async def _on_speech_stopped(self, event: dict) -> None:
        item_id = self._pending_item_id or _id("item")
        await self.send(
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": item_id,
                "audio_end_ms": event["audio_end_ms"],
            }
        )
        audio = event.get("audio") or b""
        if len(audio) < int(config.INPUT_SAMPLE_RATE * 0.35) * 2:  # under ~350 ms
            self._user_speaking = False
            if not self._fragments:
                self._pending_item_id = ""
            return

        # Transcribe this fragment now, in parallel with the grace window
        # below. Because transcription takes longer than the window, waiting
        # for a possible continuation costs no extra wall-clock time.
        seconds = len(audio) / 2 / config.INPUT_SAMPLE_RATE
        self._fragments.append((asyncio.create_task(providers.transcribe(audio)), seconds))
        self._arm_grace()

    def _arm_grace(self) -> None:
        """Wait a beat for the visitor to continue before treating this as a turn."""
        self._cancel_grace()
        self._grace = asyncio.create_task(self._finalize_after_grace())

    def _cancel_grace(self) -> None:
        if self._grace and not self._grace.done():
            self._grace.cancel()
        self._grace = None

    async def _finalize_after_grace(self) -> None:
        try:
            await asyncio.sleep(config.TURN_GRACE_MS / 1000)
        except asyncio.CancelledError:
            return
        fragments, self._fragments = self._fragments, []
        item_id, self._pending_item_id = self._pending_item_id or _id("item"), ""
        if fragments:
            self._start_turn(self._audio_turn(item_id, fragments))

    async def _on_item_create(self, item: dict[str, Any]) -> None:
        if item.get("type") != "message":
            return
        texts: list[str] = []
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in {"input_text", "text"}:
                texts.append(str(part.get("text") or ""))
        text = " ".join(t for t in texts if t).strip()
        if not text:
            return
        if item.get("role", "user") != "user":
            return  # Only the server speaks for the assistant.
        self._typed = text[:MAX_TYPED_CHARS]
        self._playback_dropped()  # The page stops talking when something is typed.

    async def _on_response_create(self, _response: dict[str, Any]) -> None:
        if not self._typed and (self._active_response_id or (self._turn and not self._turn.done())):
            await self.send_error(
                "A response is already active.", "conversation_already_has_active_response"
            )
            return
        self._start_turn(self._text_turn())

    # ── turn execution ───────────────────────────────────────────────────

    def _start_turn(self, coro) -> None:
        # A new turn does not cancel its predecessor here. An audio turn first
        # transcribes and only supersedes the running turn once it has real
        # words (see `_audio_turn`), so a stray noise cannot discard a reply
        # in progress. Until then the predecessor is held here.
        previous = self._turn
        self._previous_turn = previous if (previous and not previous.done()) else None

        task = asyncio.create_task(coro)
        self._turn = task

        def _done(t: asyncio.Task) -> None:
            if t is self._turn:
                self._turn = None
            with contextlib.suppress(asyncio.CancelledError):
                exc = t.exception()
                if exc:
                    logger.exception("turn failed", exc_info=exc)

        task.add_done_callback(_done)

    async def _cancel_turn(self, status: str = "cancelled") -> None:
        self._cancel_grace()
        for stt_task, _ in self._fragments:
            stt_task.cancel()
        self._fragments = []
        self._pending_item_id = ""

        task = self._turn
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._active_response_id:
            await self._finish_response(self._active_response_id, status=status, transcript="")

    async def _supersede_previous(self) -> None:
        """Cancel the turn this one replaces, and close out its response."""
        previous = self._previous_turn
        self._previous_turn = None
        if previous and not previous.done():
            previous.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await previous
        if self._active_response_id:
            await self._finish_response(self._active_response_id, "cancelled", "")

    async def _audio_turn(
        self, item_id: str, fragments: list[tuple[asyncio.Task, float]]
    ) -> None:
        started = time.perf_counter()
        try:
            texts = await asyncio.gather(*(task for task, _ in fragments))
        except Exception as exc:
            self._user_speaking = False
            await self.send_error(f"Transcription failed: {exc}", "stt_error")
            return

        seconds = sum(duration for _, duration in fragments)
        # Drop hallucinated fragments individually, then stitch what is left
        # back into the single thing the visitor actually said.
        kept = [
            text.strip()
            for text, (_, duration) in zip(texts, fragments)
            if text.strip() and not providers.looks_hallucinated(text, duration)
        ]
        utterance = " ".join(kept)

        logger.info(
            "STT %.0f ms, %d fragment(s) -> %r",
            (time.perf_counter() - started) * 1000,
            len(fragments),
            utterance[:110],
        )

        if not utterance or providers.looks_hallucinated(utterance, seconds):
            # Noise, not speech. Let whatever is already speaking carry on.
            logger.info("Discarding %.2fs non-speech segment: %r", seconds, utterance[:60])
            self._user_speaking = False
            return

        # Real words: this turn now replaces any reply still in progress.
        await self._supersede_previous()
        self._user_speaking = False

        await self.send(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "content_index": 0,
                "transcript": utterance,
            }
        )

        await self._answer(utterance, t0=started)

    async def _answer(self, utterance: str, *, t0: float, typed: bool = False) -> None:
        """Answer one thing the visitor said or typed, and never end in silence."""
        self._asked_at = t0
        self.language = agent.language_of(utterance, self.language)
        kind = repair.classify(utterance)
        try:
            if kind and self._last_answer:
                await self._handle_repair(kind, utterance, t0=t0)
            else:
                await self._respond(utterance, t0=t0, typed=typed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Anything unhandled below this point — a provider, a parse — must
            # still end the turn with a voice. Silence is indistinguishable
            # from a dropped line.
            logger.exception("Turn failed", exc_info=exc)
            await self.send_error(str(exc), "response_error")
            response_id = self._active_response_id or _id("resp")
            if not self._active_response_id:
                await self._open_response(response_id)
            await self._speak_failure(response_id)
            await self._finish_response(response_id, "failed", "")

    async def _text_turn(self) -> None:
        """A client-driven `response.create`: a typed message, or the opening."""
        typed, self._typed = self._typed, ""
        if typed:
            # Typing over the assistant interrupts it, exactly as speaking does.
            await self._supersede_previous()
            self._greeted = True
            await self._answer(typed, t0=time.perf_counter(), typed=True)
        elif not self._greeted:
            await self._speak_opening()
        else:
            logger.debug("session %s: response.create with nothing to answer", self.id)

    # ── the fixed lines ──────────────────────────────────────────────────

    async def _open_response(self, response_id: str) -> None:
        self._active_response_id = response_id
        self._partial = ""
        await self.send(
            {
                "type": "response.created",
                "response": {"id": response_id, "status": "in_progress", "object": "realtime.response"},
            }
        )

    def _line(self, template: dict[str, str]) -> str:
        return agent.scripted(template, voice=self.voice, language=self.language)

    async def _speak_opening(self) -> None:
        """Greet the visitor. Fixed wording, so nothing has to be generated
        before they hear a voice."""
        self._greeted = True
        response_id = _id("resp")
        await self._open_response(response_id)
        line = self._line(config.RESUMED if self._resumed else config.OPENING)
        try:
            await self._say_scripted(response_id, line)
        except Exception:
            logger.exception("Could not speak the opening")
        await self._finish_response(response_id, "completed", line)

    async def _say_scripted(self, response_id: str, text: str) -> None:
        """A scripted line is part of the conversation: remembered and repeatable."""
        self.history.append({"role": "assistant", "content": text})
        self._last_answer = self._partial = text
        self._last_answer_audio = None
        self._last_interrupted = False
        # The words go out first, so the page shows what is meant to be said
        # even when the voice is unavailable, and why it is silent.
        await self._send_words(response_id, text)
        try:
            self._last_answer_audio = await self._voice_line(response_id, text)
        except Exception as exc:
            await self._send_voice_error(exc)
            raise
        await self.send(
            {
                "type": "response.output_audio_transcript.done",
                "response_id": response_id,
                "item_id": response_id,
                "content_index": 0,
                "transcript": text,
            }
        )

    async def _respond(self, utterance: str, *, t0: float, typed: bool = False) -> None:
        """Answer one thing the visitor said."""
        self._recorded_question = utterance
        self.history.append({"role": "user", "content": utterance})
        response_id = _id("resp")
        await self._open_response(response_id)
        whole = script.asks_for_all(utterance)
        detail = whole or script.asks_for_detail(utterance)
        notes = [agent.ALL_NOTE if whole else agent.DETAIL_NOTE if detail else agent.PLAIN_NOTE]
        if self._ended:
            notes.append(agent.ENDED_NOTE)
        elif typed:
            notes.append(agent.TYPED_NOTE)
        if people := knowledge.misheard_people(self._recorded_question):
            names = " or ".join(f"{person['en']} ({person['ar']})" for person in people)
            notes.append(agent.MISHEARD_NOTE.format(names=names))
        messages = agent.build_messages(
            self._chat_history(), voice=self.voice, language=self.language, note="\n- ".join(notes)
        )
        await self._stream_response(response_id, messages, t0=t0, detail=detail, whole=whole)

    async def _handle_repair(self, kind: str, utterance: str, *, t0: float) -> None:
        """Serve "say that again" without treating it as an answer."""
        self._recorded_question = utterance
        # Still part of the conversation: the model should know the visitor
        # missed the previous line when it rephrases it.
        self.history.append({"role": "user", "content": utterance})
        response_id = _id("resp")
        await self._open_response(response_id)

        if kind == "repeat":
            # The same words again: from the rendered audio when the line was
            # finished, which is instant, or voiced afresh when it was cut off.
            logger.info("Repeat request: replaying the previous line")
            await self._send_words(response_id, self._last_answer)
            self._partial = self._last_answer
            if self._last_answer_audio is not None:
                await self._send_audio(response_id, self._last_answer_audio)
            else:
                try:
                    self._last_answer_audio = await self._voice_line(response_id, self._last_answer)
                except Exception as exc:
                    await self._send_voice_error(exc)  # It is on the page to read again.
            await self.send(
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": response_id,
                    "item_id": response_id,
                    "content_index": 0,
                    "transcript": self._last_answer,
                }
            )
            await self._finish_response(response_id, "completed", self._last_answer)
            return

        # "I didn't follow": say the previous line again in plainer words.
        logger.info("Clarify request: rephrasing the previous line")
        messages = agent.build_messages(
            self._chat_history(), voice=self.voice, language=self.language, note=agent.CLARIFY_NOTE
        )
        await self._stream_response(response_id, messages, t0=t0)

    async def _speak_failure(self, response_id: str) -> None:
        """Voice a short apology when a turn could not be completed."""
        line = self._line(config.FAILURE_REPLY)
        try:
            await self._send_words(response_id, line)
            await self._voice_line(response_id, line)
        except Exception:
            logger.exception("Could not speak the failure notice")

    # ── the model's turns ────────────────────────────────────────────────

    async def _stream_response(
        self,
        response_id: str,
        messages: list[dict[str, Any]],
        *,
        t0: float,
        detail: bool = False,
        whole: bool = False,
    ) -> None:
        """Speak a streamed reply from the model: at length if the visitor asked
        for `detail`, and without a limit if they asked for the `whole` list."""
        transcript_parts: list[str] = []
        rendered: list[np.ndarray] = []
        shown = wanted = ""
        limit = agent.DETAIL_WORDS if detail else agent.PLAIN_WORDS
        words, complete, skipping, cut = 0, True, False, False
        said: list[str] = []
        leaving = script.visitor_is_leaving(self._recorded_question)
        # Whether this reply has asked the visitor something. A sign-off
        # that follows a question is dropped before it is spoken: hanging up
        # on a question the visitor has not answered is the one thing the
        # model does that a person on the line would never forgive.
        asked = False

        try:
            effort = {"effort": config.LLM_DETAIL_EFFORT, "max_tokens": config.LLM_DETAIL_MAX_TOKENS} if detail else {}
            async for event in self._worded(messages, **effort):
                if "show" in event:
                    # One page per reply: the first one named is the answer.
                    if not wanted and knowledge.card(event["show"], self.language):
                        wanted = event["show"]
                    elif not wanted:
                        logger.warning("The model named a page that does not exist: %r", event["show"])
                    # The words about it may still be on their way.
                    if wanted and not shown and script.mentions_page(self._partial if transcript_parts else ""):
                        shown = await self._show_card(wanted, response_id)
                    continue
                if "done" in event:
                    break

                chunk = event["text"]
                if (
                    asked
                    or script.asks_question(chunk)
                    or not (leaving or script.is_only_farewell(" ".join([*transcript_parts, chunk])))
                ):
                    kept = script.without_farewell(chunk)
                    if kept != chunk:
                        logger.info("dropped a farewell the visitor had not asked for")
                    chunk = kept
                    if not chunk:
                        continue
                kept = []
                for sentence in agent.sentences(chunk):
                    ends = sentence[-1] in ".!?؟"
                    if complete and not skipping and agent.says_again(sentence, said):
                        logger.info("said twice, dropped: %s", sentence)
                        skipping = not ends
                        continue
                    # A sentence comes in pieces: one that was left out is left
                    # out to its end, and one that was begun is finished.
                    if skipping or (words >= limit and complete and not whole and not script.offers_page(sentence)):
                        logger.info("left out, %d words in: %s", words, sentence)
                        skipping, cut = not ends, True
                        continue
                    kept.append(sentence)
                    said.append(sentence)
                    words += len(sentence.split())
                    complete = ends
                chunk = " ".join(kept)
                if not chunk:
                    continue
                if script.asks_question(chunk):
                    asked = True
                transcript_parts.append(chunk)
                self._partial = " ".join(transcript_parts)
                if len(transcript_parts) == 1:
                    logger.info("reply worded in %.0f ms", (time.perf_counter() - t0) * 1000)
                # A joining space: the page strings these pieces together.
                await self._send_words(response_id, chunk if len(transcript_parts) == 1 else f" {chunk}")

                try:
                    rendered.append(await self._voice_line(response_id, chunk))
                except Exception as exc:
                    await self._send_voice_error(exc)
                    continue

        except asyncio.CancelledError:
            # Cut short by a barge-in. Keep what was actually said: it belongs
            # in the history so the model knows what the visitor heard.
            partial = " ".join(transcript_parts).strip()
            if partial:
                self.history.append({"role": "assistant", "content": partial})
                self._last_answer = partial
                self._last_answer_audio = None  # Its last line never finished.
            self._last_interrupted = True
            logger.info("Reply interrupted after %d chunk(s)", len(transcript_parts))
            raise
        except Exception as exc:
            await self.send_error(str(exc), "response_error")
            if transcript_parts:
                # What was heard is part of the conversation, finished or not.
                self._last_answer = " ".join(transcript_parts)
                self._last_answer_audio = None
                self.history.append({"role": "assistant", "content": self._last_answer})
            else:
                # Nothing was spoken, so the visitor is sitting in silence
                # with no idea the turn died. Say so rather than leaving the
                # line dead.
                await self._speak_failure(response_id)
            await self._finish_response(response_id, "failed", " ".join(transcript_parts))
            return

        # A page nobody asked for and the reply says nothing about is a reflex of
        # the model's, and only puzzles the visitor: who owns Alat needs no form.
        if wanted and not shown and (detail or cut or not transcript_parts or script.mentions_page(" ".join(transcript_parts))):
            shown = await self._show_card(wanted, response_id)

        # A page with not a word said would leave a listener in silence, and an
        # answer that was cut down owes the visitor the way to the rest.
        rest = cut and shown and not script.offers_page(" ".join(transcript_parts))
        if rest or (shown and not transcript_parts):
            line = self._line(config.REST_ON_PAGE if rest else config.PAGE_SHOWN)
            transcript_parts.append(line)
            await self._send_words(response_id, line if len(transcript_parts) == 1 else f" {line}")
            with contextlib.suppress(Exception):
                rendered.append(await self._voice_line(response_id, line))

        full = " ".join(transcript_parts).strip()
        if full:
            # The tag goes back into the history, or the model learns from its
            # own past replies to promise a page without showing one.
            remembered = f"{full} [[{shown}]]" if shown else full
            self.history.append({"role": "assistant", "content": remembered})
            self._last_answer = full
            self._last_answer_audio = np.concatenate(rendered) if rendered else None
        self._last_interrupted = False
        await self.send(
            {
                "type": "response.output_audio_transcript.done",
                "response_id": response_id,
                "item_id": response_id,
                "content_index": 0,
                "transcript": full,
            }
        )
        await self._finish_response(response_id, "completed", full)

        if full and script.is_farewell(full):
            await self._end_call(max(0.0, self._plays_until - time.monotonic()))

    async def _worded(self, messages: list[dict[str, Any]], **effort) -> AsyncIterator[dict[str, Any]]:
        """The model's reply in speakable pieces, in the visitor's language. The
        facts hold both languages, and now and then the model answers in the one
        it found the fact in: that shows in the first words, before any is
        spoken, so it is asked again."""
        for last_try in (False, True):
            slipped = False
            stream = agent.speakable_chunks(agent.split_tags(providers.stream_chat(messages, **effort)))
            async with contextlib.aclosing(stream) as events:
                started = last_try
                async for event in events:
                    if "text" in event and not started:
                        started = True
                        if agent.language_of(event["text"], self.language) != self.language:
                            logger.info("asked again, for a reply in %r: %s", self.language, event["text"])
                            slipped = True
                            break
                    yield event
            if not slipped:
                return
            asked = messages[-1]
            wanted = "Answer in English." if self.language == "en" else "الجواب بالعربي."
            messages = [*messages[:-1], {**asked, "content": f"{asked['content']}\n\n({wanted})"}]

    async def _show_card(self, key: str, response_id: str) -> str:
        """Put one page of alat.com on the visitor's screen."""
        card = knowledge.card(key, self.language)
        if self.recorder is not None:
            self.recorder.add_card(key)
        await self.send({"type": "alat.card.show", "response_id": response_id, "card": card})
        return key

    async def _end_call(self, drain_seconds: float) -> None:
        """The agent said goodbye. Tell the client, so it can hang up.

        Audio reaches the browser far faster than it plays, so the farewell
        is still in the visitor's ear when this is sent; `drain_ms` is how
        long the client should let playback run before closing the line.
        """
        self._ended = True
        logger.info("session %s: call ended by the agent's farewell", self.id)
        await self.send(
            {
                "type": "alat.call.ended",
                "reason": "farewell",
                "drain_ms": int(drain_seconds * 1000),
            }
        )

    async def _send_words(self, response_id: str, text: str) -> None:
        """The words being spoken, for the page to show."""
        await self.send(
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": response_id,
                "item_id": response_id,
                "content_index": 0,
                "delta": text,
            }
        )

    async def _voice_line(self, response_id: str, text: str) -> np.ndarray:
        """Say one line, sending the audio on as it is generated. Returns all of it."""
        dropped = False

        async def pass_on(block: np.ndarray) -> None:
            nonlocal dropped
            # Once part of a line has been withheld the rest goes with it: a
            # sentence that resumes in the middle is worse than one cut short.
            dropped = dropped or self._user_speaking
            if not dropped:
                await self._send_audio(response_id, block)

        return await providers.synthesize(text, self.voice, pass_on, self._link)

    async def _send_audio(self, response_id: str, pcm: np.ndarray) -> None:
        for offset in range(0, pcm.size, AUDIO_DELTA_SAMPLES):
            if self._user_speaking:
                # Someone is talking; stop feeding the speaker. If it turns
                # out to be noise the turn resumes on the next line.
                return
            block = pcm[offset : offset + AUDIO_DELTA_SAMPLES]
            await self.send(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "item_id": response_id,
                    "content_index": 0,
                    "delta": base64.b64encode(block.tobytes()).decode("ascii"),
                }
            )
            if self._asked_at:
                logger.info("reply audio out in %.0f ms", (time.perf_counter() - self._asked_at) * 1000)
                self._asked_at = 0.0
            starts = max(time.monotonic(), self._plays_until)
            self._plays_until = starts + block.size / config.OUTPUT_SAMPLE_RATE
            if self.recorder is not None:
                self.recorder.add_agent(starts, block)
            # Yield to the event loop so an incoming barge-in is seen promptly.
            await asyncio.sleep(0)

    def _playback_dropped(self) -> None:
        """The page has just silenced whatever it had not played yet."""
        self._plays_until = 0.0
        if self.recorder is not None:
            self.recorder.cut_agent()

    async def _finish_response(self, response_id: str, status: str, transcript: str) -> None:
        if self._active_response_id != response_id:
            return
        self._active_response_id = ""
        if self.recorder is not None:
            self.recorder.add_turn(
                self._recorded_question, transcript or self._partial, self.language
            )
            self._recorded_question = ""
        await self.send(
            {
                "type": "response.done",
                "response": {
                    "id": response_id,
                    "object": "realtime.response",
                    "status": status,
                    "output": (
                        [
                            {
                                "id": response_id,
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_audio", "transcript": transcript}],
                            }
                        ]
                        if transcript
                        else []
                    ),
                },
            }
        )

    def _chat_history(self) -> list[dict[str, Any]]:
        """Recent turns, in the shape a chat completion takes."""
        return self.history[-MAX_HISTORY_MESSAGES:]
