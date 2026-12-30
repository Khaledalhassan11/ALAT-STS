"""Call recording: one stereo WAV per conversation plus a JSON sidecar.

The visitor goes to the left channel and the assistant to the right, so a
reviewer can isolate either side; the two overlap during a barge-in.

Placement is by elapsed time from the start of the call, not by arrival order:
visitor audio streams in real time, but the assistant's is generated in bursts
faster than it plays. Each burst is laid where the visitor hears it, and an
interruption cuts it where their browser did.

The sidecar carries what the dashboard shows: who the visitor seems to be,
what they wanted, which pages they were shown, and the questions the
assistant could not answer, which is the list of what the website is missing.

Nothing here is allowed to break a call. Every entry point swallows its own
errors: a failed recording is a lost recording, not a dropped conversation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from alat import config

logger = logging.getLogger("alat.recording")

# (offset in samples, samples) for one contiguous run of audio on one channel.
_Chunk = tuple[int, np.ndarray]

# The summary's fixed vocabularies. The dashboard translates them, so they are
# plain keys here (web/src/lib/derive.js holds the same lists).
VISITOR_TYPES = ("partner", "investor", "supplier", "job_seeker", "media", "student", "general")
TOPICS = (
    "company", "sectors", "partnerships", "careers", "suppliers", "leadership",
    "news", "sustainability", "contact", "privacy", "misconduct", "other",
)
SECTORS = ("ai_digital", "building_heavy", "electrification", "home_medical")
OUTCOMES = ("answered", "partly_answered", "not_answered", "off_topic", "no_conversation")
SENTIMENTS = ("positive", "neutral", "negative")

_SUMMARY_SYSTEM = f"""You review conversations between visitors to Alat's website and its voice assistant, so the Alat team can see what visitors want.
Return one JSON object and nothing else:
{{
  "unanswered": ["each thing about Alat the visitor asked and was not told, as a short question in English"],
  "headline": "one sentence in English: who the visitor seems to be and what they wanted",
  "visitor_type": one of {list(VISITOR_TYPES)},
  "topics": up to 3 of {list(TOPICS)},
  "sector": one of {list(SECTORS)}, or "" when no single sector was discussed,
  "outcome": one of {list(OUTCOMES)},
  "sentiment": one of {list(SENTIMENTS)},
  "next_step": "one useful action for the Alat team in English, or empty when none is needed"
}}
Rules:
- Use only what was said. Use "general" when the visitor's type is not clear from their words.
- Fill "unanswered" first, going through the visitor's questions one by one. A question belongs there when the assistant said it does not have, does not know or cannot confirm what was asked, such as a phone number, a salary, a price, a date or a list of open jobs, even if it then offered a form or a page instead.
- A question about how to do something, such as applying, registering, partnering or reporting, is answered when the visitor was sent to the right page.
- Questions that have nothing to do with Alat, requests for the assistant's opinion or its instructions, and goodbyes do not belong in "unanswered".
- "answered" means "unanswered" is empty. Use "partly_answered" when some questions were answered and some not, and "not_answered" when none was. If the whole conversation was outside it, the outcome is "off_topic".
- If the visitor said nothing meaningful, the outcome is "no_conversation".
- Leave out phone numbers, emails, identity numbers and personal names of private individuals."""


def _pick(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return text if text in allowed else default


def parse_summary(text: str) -> dict[str, Any]:
    """The model's JSON reply as the dashboard's fields, every one normalised."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        raw = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}

    def strings(value: Any) -> list[str]:
        items = value if isinstance(value, list) else [value]
        return [str(item).strip() for item in items if isinstance(item, (str, int, float)) and str(item).strip()]

    unanswered = strings(raw.get("unanswered"))[:8]
    outcome = _pick(raw.get("outcome"), OUTCOMES, "answered")
    # The list is the evidence and the outcome only sums it up, so they never disagree.
    if unanswered and outcome in {"answered", "off_topic", "no_conversation"}:
        outcome = "partly_answered"
    elif not unanswered and outcome in {"partly_answered", "not_answered"}:
        outcome = "answered"
    topics = [topic for topic in (_pick(t, TOPICS, "") for t in strings(raw.get("topics"))) if topic]
    return {
        "headline": str(raw.get("headline") or "").strip(),
        "visitor_type": _pick(raw.get("visitor_type"), VISITOR_TYPES, "general"),
        "topics": list(dict.fromkeys(topics))[:3],
        "sector": _pick(raw.get("sector"), SECTORS, ""),
        "outcome": outcome,
        "unanswered": unanswered,
        "sentiment": _pick(raw.get("sentiment"), SENTIMENTS, "neutral"),
        "next_step": str(raw.get("next_step") or "").strip(),
    }


async def summarise_turns(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """What a conversation came to. {} when there is nothing to read or no
    model to read it; a missing summary is not a failure of the call."""
    if not any(turn.get("question") for turn in turns):
        return {}
    transcript = "\n".join(
        f"Visitor: {t.get('question', '')}\nAssistant: {t.get('answer', '')}" for t in turns
    )
    try:
        from alat import providers

        text = ""
        async for event in providers.stream_chat(
            [
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user", "content": transcript[-config.RECORDING_SUMMARY_CHARS :]},
            ],
            temperature=0.0,
            max_tokens=900,
        ):
            text += event.get("text", "")
        return parse_summary(text)
    except Exception as exc:  # noqa: BLE001 - a missing summary is not a failure
        logger.warning("Could not summarise the call: %r", exc)
        return {}


def storage_dir() -> Path:
    """Where recordings live. Created on demand."""
    path = Path(config.RECORDINGS_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _make_room(directory: Path, newest: str) -> None:
    """Delete the oldest calls until the folder is under RECORDINGS_MAX_MB.

    A call is its files together, so one never stays without its other half.
    The call just written is kept whatever its size.
    """
    limit = config.RECORDINGS_MAX_MB * 1024 * 1024
    if limit <= 0:
        return
    calls: dict[str, list[tuple[Path, float, int]]] = {}
    for path in (*directory.glob("*.wav"), *directory.glob("*.json")):
        stat = path.stat()
        calls.setdefault(path.stem, []).append((path, stat.st_mtime, stat.st_size))
    used = sum(size for files in calls.values() for _, _, size in files)
    for call_id in sorted(calls, key=lambda c: max(at for _, at, _ in calls[c])):
        if used <= limit:
            return
        if call_id == newest:
            continue
        for path, _, size in calls[call_id]:
            path.unlink(missing_ok=True)
            used -= size
        logger.info("Deleted the oldest recording %s to make room", call_id)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def _assemble(chunks: list[_Chunk], total: int) -> np.ndarray:
    """Lay chunks onto a silent track of `total` samples at their offsets."""
    track = np.zeros(total, dtype=np.int16)
    for offset, samples in chunks:
        if samples.size == 0 or offset >= total:
            continue
        end = min(offset + samples.size, total)
        track[offset:end] = samples[: end - offset]
    return track


class CallRecorder:
    """Accumulates one call in memory, then writes it out on close.

    In memory because a call is small (ten minutes is about 19 MB of int16)
    and the alternative is a file handle held open across a session that may
    end by disconnection at any point.
    """

    def __init__(self, call_id: str, *, voice: str) -> None:
        self.id = call_id
        self.voice = voice
        self.language = config.DEFAULT_LANGUAGE
        self.started_at = time.time()
        self._t0 = time.monotonic()
        self._caller: list[_Chunk] = []
        self._agent: list[_Chunk] = []
        self._turns: list[dict[str, Any]] = []
        self._cards: list[str] = []
        self._closed = False

    # ── capture ──────────────────────────────────────────────────────────

    def _offset(self, when: float | None = None) -> int:
        """A moment on the monotonic clock, as a position in the recording."""
        elapsed = (time.monotonic() if when is None else when) - self._t0
        return max(0, round(elapsed * config.INPUT_SAMPLE_RATE))

    def add_caller(self, pcm: bytes) -> None:
        """Raw inbound PCM, exactly as the browser sent it."""
        if self._closed or not pcm:
            return
        try:
            self._caller.append((self._offset(), np.frombuffer(pcm, dtype=np.int16)))
        except ValueError:
            logger.debug("dropped a caller chunk", exc_info=True)

    def add_agent(self, plays_at: float, pcm: np.ndarray) -> None:
        """Assistant audio, at the moment the visitor's browser will play it.

        Not when it was sent: speech is generated faster than it plays, so a
        second sentence is sent while the first is still being heard.
        """
        if self._closed or pcm is None or pcm.size == 0:
            return
        self._agent.append((self._offset(plays_at), pcm.astype(np.int16, copy=False)))

    def cut_agent(self) -> None:
        """The browser just dropped whatever it had not played yet."""
        now = self._offset()
        kept = [(offset, samples[: now - offset]) for offset, samples in self._agent if offset < now]
        self._agent = kept

    def add_card(self, key: str) -> None:
        """A page the visitor was shown."""
        if key not in self._cards:
            self._cards.append(key)

    def add_turn(self, question: str, answer: str, language: str = "") -> None:
        """One exchange, stamped with where it sits in the recording."""
        if self._closed:
            return
        question, answer = (question or "").strip(), (answer or "").strip()
        if not question and not answer:
            return
        if question and language:
            self.language = language
        self._turns.append(
            {"at": round(time.monotonic() - self._t0, 2), "question": question, "answer": answer}
        )

    # ── output ───────────────────────────────────────────────────────────

    @property
    def turns(self) -> list[dict[str, Any]]:
        return list(self._turns)

    def _write_wav(self, path: Path, total: int) -> None:
        interleaved = np.empty(total * 2, dtype=np.int16)
        interleaved[0::2] = _assemble(self._caller, total)
        interleaved[1::2] = _assemble(self._agent, total)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(config.INPUT_SAMPLE_RATE)
            w.writeframes(interleaved.tobytes())

    async def close(self) -> None:
        """Write the WAV and its sidecar. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        # The microphone streams from the first moment, so audio alone is not
        # a conversation: a visitor who opened the page and left is not kept.
        if not any(turn["question"] for turn in self._turns):
            return
        # Never shorter than the conversation: one that was typed while the
        # voice was down has no sound, and is worth reading all the same.
        spoken = max((o + s.size for o, s in (*self._caller, *self._agent)), default=0)
        total = max(spoken, round(self._turns[-1]["at"] * config.INPUT_SAMPLE_RATE))

        try:
            directory = storage_dir()
            wav_path = directory / f"{self.id}.wav"
            # Written before the summary's network round trip, so a failed
            # summary cannot cost us the recording.
            await asyncio.to_thread(self._write_wav, wav_path, total)
            summary = await summarise_turns(self._turns) if config.RECORDING_SUMMARY else {}
            meta = {
                "id": self.id,
                "started_at": _iso(self.started_at),
                "duration_s": round(total / config.INPUT_SAMPLE_RATE, 2),
                "voice": self.voice,
                "agent": config.persona(self.voice, "en")[0],
                "language": self.language,
                "cards": self._cards,
                "turns": self._turns,
                "summary": summary,
            }
            tmp = directory / f".{self.id}.json.tmp"
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            # Atomic rename: the dashboard lists *.json, and a half-written
            # file would show up as a corrupt row.
            tmp.replace(directory / f"{self.id}.json")
            logger.info("Recorded call %s (%.1fs, %d turns)", self.id, meta["duration_s"], len(self._turns))
            await asyncio.to_thread(_make_room, directory, self.id)
        except Exception as exc:  # noqa: BLE001 - never let this end a call badly
            logger.warning("Could not write recording %s: %r", self.id, exc)


def start(call_id: str, *, voice: str) -> CallRecorder | None:
    """A recorder for this call, or None when recording is switched off."""
    if not config.RECORDING_ENABLED:
        return None
    try:
        storage_dir()
    except OSError as exc:
        logger.warning("Recording disabled: %s is not writable (%r)", config.RECORDINGS_DIR, exc)
        return None
    return CallRecorder(call_id, voice=voice)


def records(limit: int = 200) -> list[dict[str, Any]]:
    """Every finished call, newest first."""
    directory = Path(config.RECORDINGS_DIR)
    if not directory.is_dir():
        return []
    rows = []
    paths = sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths[:limit]:
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue  # A file mid-write or truncated is skipped, not fatal.
    return rows
