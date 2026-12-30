"""The three transcribers, picked by STT_PROVIDER, with the network faked.

nabeh and Groq take an OpenAI-style upload with a bearer token. Wittify ASR
(Baseer) takes its key in a header of its own and answers with the
transcript twice: as heard, and corrected.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from alat import config, providers

# Half a second of silence: the fake services do not listen to it.
UTTERANCE = np.zeros(config.INPUT_SAMPLE_RATE // 2, dtype=np.int16).tobytes()


def transcript(text: str, enhanced: str | None = None) -> httpx.Response:
    body = {
        "text": text,
        "segments": [],
        "word_timestamps_enabled": False,
        "diarization_enabled": False,
        "processing_time_seconds": 0.4,
    }
    if enhanced is not None:
        body["enhanced_text"] = enhanced
    return httpx.Response(200, json=body)


class FakeASR:
    """Answers each upload with the next scripted reply; every request kept."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[httpx.Response] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.replies:
            return self.replies.pop(0)
        return transcript("السلام عليكم", "السلام عليكم.")


@pytest.fixture
def asr(monkeypatch):
    """Wittify as the transcriber, with a key, no retry pause and a fake service."""
    monkeypatch.setattr(config, "STT_PROVIDER", "wittify")
    monkeypatch.setattr(config, "WITTIFY_ASR_API_KEY", "wasr_test")
    monkeypatch.setattr(config, "WITTIFY_ASR_ENHANCED", True)
    monkeypatch.setattr(providers, "STT_RETRY_DELAY", 0.0)
    service = FakeASR()
    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(service)))
    return service


# ── config ───────────────────────────────────────────────────────────────


def test_each_transcriber_names_its_own_key_and_model(monkeypatch):
    for provider, key, model in (
        ("nabeh", "NABEH_API_KEY", config.NABEH_STT_MODEL),
        ("groq", "GROQ_API_KEY", config.GROQ_STT_MODEL),
        ("wittify", "WITTIFY_ASR_API_KEY", "wittify-asr"),
    ):
        monkeypatch.setattr(config, "STT_PROVIDER", provider)
        assert config.stt_key()[0] == key
        assert config.stt_model() == model
    # Anything else is read as nabeh, which is what `transcribe` does with it.
    monkeypatch.setattr(config, "STT_PROVIDER", "nobody")
    assert config.stt_key()[0] == "NABEH_API_KEY"
    assert config.stt_model() == config.NABEH_STT_MODEL


# ── Wittify ──────────────────────────────────────────────────────────────


async def test_wittify_gets_the_utterance_as_a_wav_with_its_own_key_header(asr):
    text = await providers.transcribe(UTTERANCE)

    assert text == "السلام عليكم.", "the corrected transcript is the one used"
    [request] = asr.requests
    assert str(request.url) == config.WITTIFY_ASR_URL
    assert request.headers["Faheem-API-Key"] == "wasr_test"
    assert "Authorization" not in request.headers
    body = request.content
    assert b'name="file"; filename="audio.wav"' in body
    assert b"RIFF" in body and b"WAVE" in body
    for field, value in (
        ("language", config.STT_LANGUAGE),
        ("word_timestamps", "false"),
        ("enable_diarization", "false"),
    ):
        assert f'name="{field}"\r\n\r\n{value}\r\n'.encode() in body, field


async def test_wittify_falls_back_to_the_transcript_as_heard(asr, monkeypatch):
    asr.replies.append(transcript("  مرحبا  "))  # no corrected copy at all
    assert await providers.transcribe(UTTERANCE) == "مرحبا"

    asr.replies.append(transcript("مرحبا", ""))  # an empty one
    assert await providers.transcribe(UTTERANCE) == "مرحبا"

    # Switched off, the transcript as heard wins even when a correction exists.
    monkeypatch.setattr(config, "WITTIFY_ASR_ENHANCED", False)
    asr.replies.append(transcript("انا سددت", "أنا سددت."))
    assert await providers.transcribe(UTTERANCE) == "انا سددت"


async def test_a_busy_gpu_is_tried_again(asr):
    asr.replies.append(httpx.Response(503, json={"detail": "CUDA out of memory"}))
    assert await providers.transcribe(UTTERANCE) == "السلام عليكم."
    assert len(asr.requests) == 2


async def test_a_gpu_that_stays_busy_is_an_error(asr):
    asr.replies.extend(httpx.Response(503) for _ in range(providers.STT_ATTEMPTS))
    with pytest.raises(RuntimeError, match=r"Wittify ASR failed \(503\)"):
        await providers.transcribe(UTTERANCE)
    assert len(asr.requests) == providers.STT_ATTEMPTS


async def test_a_refusal_is_not_retried_and_says_what_failed(asr):
    asr.replies.append(httpx.Response(401, json={"detail": "Invalid API key"}))
    with pytest.raises(RuntimeError, match="refused the API key"):
        await providers.transcribe(UTTERANCE)

    asr.replies.append(httpx.Response(400, json={"detail": "Unsupported file type"}))
    with pytest.raises(RuntimeError, match="Unsupported file type"):
        await providers.transcribe(UTTERANCE)
    assert len(asr.requests) == 2


async def test_a_server_error_keeps_its_traceback_out_of_the_message(asr):
    """The message is shown in the browser; the service's 500 body is a stack trace."""
    asr.replies.append(httpx.Response(500, json={"detail": "Traceback (most recent call last): ..."}))
    with pytest.raises(RuntimeError) as failure:
        await providers.transcribe(UTTERANCE)
    assert str(failure.value) == "Wittify ASR failed (500)"
    assert len(asr.requests) == 1


async def test_the_wait_for_wittify_is_bounded(asr):
    await providers.transcribe(UTTERANCE)
    [request] = asr.requests
    assert request.extensions["timeout"]["read"] == providers.STT_TIMEOUT


async def test_a_service_that_never_answers_says_so(asr, monkeypatch):
    """Seen live: the route takes the upload and never replies. The browser
    shows this message, so it has to say more than an empty ReadTimeout."""

    def never_answers(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(never_answers)))
    with pytest.raises(RuntimeError, match=f"did not answer within {providers.STT_TIMEOUT:.0f}s"):
        await providers.transcribe(UTTERANCE)


async def test_a_missing_wittify_key_is_a_clear_error(asr, monkeypatch):
    monkeypatch.setattr(config, "WITTIFY_ASR_API_KEY", "")
    with pytest.raises(RuntimeError, match="WITTIFY_ASR_API_KEY"):
        await providers.transcribe(UTTERANCE)
    assert asr.requests == []


# ── nabeh and Groq ───────────────────────────────────────────────────────


async def test_nabeh_and_groq_still_take_a_bearer_token(monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": " نعم "})

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(config, "NABEH_API_KEY", "nabeh_test")
    monkeypatch.setattr(config, "GROQ_API_KEY", "groq_test")

    for provider in ("nabeh", "groq"):
        monkeypatch.setattr(config, "STT_PROVIDER", provider)
        assert await providers.transcribe(UTTERANCE) == "نعم"

    nabeh, groq = seen
    assert str(nabeh.url) == config.NABEH_STT_URL
    assert nabeh.headers["Authorization"] == "Bearer nabeh_test"
    assert "Faheem-API-Key" not in nabeh.headers
    assert str(groq.url) == f"{config.GROQ_BASE_URL}/audio/transcriptions"
    assert groq.headers["Authorization"] == "Bearer groq_test"


# ── one after another ────────────────────────────────────────────────────


@pytest.fixture
def chain(monkeypatch):
    """Nabeh, then Wittify, then Groq, each with a scripted answer. `asked` is
    who was sent the audio, in order."""
    import asyncio

    answers: dict = {"nabeh": "من نبيه", "wittify": "من وتيفاي", "groq": "من جروق"}
    asked: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        name = next(n for n in answers if n in request.url.host)
        asked.append(name)
        answer = answers[name]
        if answer is None:
            await asyncio.sleep(30)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"detail": "no"})
        return httpx.Response(200, json={"text": answer, "language": "Arabic"})

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(config, "STT_PROVIDER", "nabeh,wittify,groq")
    monkeypatch.setattr(providers, "STT_HANDOVER", 0.05)
    return answers, asked


async def test_nabeh_is_asked_first_and_alone(chain):
    _, asked = chain
    assert await providers.transcribe(UTTERANCE) == "من نبيه"
    assert asked == ["nabeh"]


@pytest.mark.parametrize("trouble", [500, 401, None, "(القانون): " * 9])
async def test_wittify_takes_over_when_nabeh_fails_stalls_or_gets_stuck(chain, trouble):
    answers, asked = chain
    answers["nabeh"] = trouble
    assert await providers.transcribe(UTTERANCE) == "من وتيفاي"
    assert asked == ["nabeh", "wittify"]


async def test_groq_is_the_last_resort(chain):
    answers, asked = chain
    answers.update(nabeh=500, wittify=None)
    assert await providers.transcribe(UTTERANCE) == "من جروق"
    assert asked == ["nabeh", "wittify", "groq"]


async def test_an_outage_is_waited_for_once_and_nabeh_comes_back(chain):
    answers, asked = chain
    answers["nabeh"] = None
    await providers.transcribe(UTTERANCE)
    asked.clear()
    assert await providers.transcribe(UTTERANCE) == "من وتيفاي"
    assert asked == ["wittify"]
    providers._stt_benched.clear()  # as half a minute does
    answers["nabeh"] = "رجعنا"
    assert await providers.transcribe(UTTERANCE) == "رجعنا"


async def test_noise_is_an_answer_not_a_failure(chain):
    answers, asked = chain
    answers["nabeh"] = "@@@ضوضاء"
    assert await providers.transcribe(UTTERANCE) == ""
    assert asked == ["nabeh"]


async def test_when_all_three_fail_it_is_an_error(chain):
    answers, _ = chain
    answers.update(nabeh=500, wittify=500, groq=500)
    with pytest.raises(httpx.HTTPStatusError):
        await providers.transcribe(UTTERANCE)


def test_one_without_a_key_is_left_out(monkeypatch):
    monkeypatch.setattr(config, "STT_PROVIDER", "nabeh, wittify, groq")
    assert config.stt_order() == ["nabeh", "wittify", "groq"]
    monkeypatch.setattr(config, "WITTIFY_ASR_API_KEY", "")
    assert config.stt_order() == ["nabeh", "groq"]
    for name in ("NABEH_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setattr(config, name, "")
    assert config.stt_key() == ("NABEH_API_KEY", "")


# ── Nabeh and Groq together ──────────────────────────────────────────────


@pytest.fixture
def both(monkeypatch):
    """What each says, how long it takes, or the status it fails with."""
    import asyncio

    answers = {"nabeh": ("نعم", 0.0), "groq": ("Yes", "English", 0.0)}

    async def handler(request: httpx.Request) -> httpx.Response:
        name = "groq" if "groq" in str(request.url) else "nabeh"
        *said, delay = answers[name]
        await asyncio.sleep(delay)
        if isinstance(said[0], int):
            return httpx.Response(said[0])
        return httpx.Response(200, json=dict(zip(("text", "language"), said)))

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(config, "STT_PROVIDER", "auto")
    monkeypatch.setattr(providers, "STT_WAIT_FOR_GROQ", 0.05)
    monkeypatch.setattr(providers, "STT_WAIT_FOR_NABEH", 0.05)
    return answers


@pytest.mark.parametrize(
    ("nabeh", "groq", "used"),
    [
        # Seen on real clips: Nabeh translates noisy English, Groq mistakes short Arabic for English.
        (("أنا طالبة", 0.0), ("I am a fresh graduate", "English", 0.0), "I am a fresh graduate"),
        (("لا.", 0.0), ("Look.", "English", 0.0), "لا."),
        (("تمام", 0.0), ("For mom.", "English", 0.0), "تمام"),
        (("متى يخلص المصنع", 0.0), ("بس أين يخلص المصنع", "Arabic", 0.0), "متى يخلص المصنع"),
        # An English sentence does not wait; a slow or dead one does not hold up the other.
        (("...", 9.0), ("Who owns the company?", "English", 0.0), "Who owns the company?"),
        (("متى يخلص المصنع", 0.0), ("...", "Arabic", 9.0), "متى يخلص المصنع"),
        (("متى يخلص المصنع", 0.0), (500, 0.0), "متى يخلص المصنع"),
        ((500, 0.0), ("بس أين يخلص المصنع", "Arabic", 0.1), "بس أين يخلص المصنع"),
        (("...", 9.0), ("بس أين يخلص المصنع", "Arabic", 0.0), "بس أين يخلص المصنع"),
    ],
)
async def test_each_recogniser_is_used_for_what_it_hears_best(both, nabeh, groq, used):
    both.update(nabeh=nabeh, groq=groq)
    assert await providers.transcribe(UTTERANCE) == used


@pytest.mark.parametrize(
    ("plain", "named", "used"),
    [
        (("What does Allah do?", "english"), ("What does Alat do?", "english"), "What does Alat do?"),
        # The hint makes Whisper hear Arabic as English, so it has no say in the language.
        (("من رئيسه", "arabic"), ("And the name is Raysa.", "english"), "مين رئيسه؟"),
        (("Who owns it?", "english"), ("A", "english"), "Who owns it?"),
        (("Who owns it?", "english"), None, "Who owns it?"),
    ],
)
async def test_the_name_hint_only_corrects_english(monkeypatch, plain, named, used):
    async def groq(wav, prompt=""):
        if prompt and named is None:
            raise RuntimeError("busy")
        return named if prompt else plain

    async def nabeh(wav):
        return "مين رئيسه؟"

    monkeypatch.setattr(providers, "_transcribe_groq", groq)
    monkeypatch.setattr(providers, "_transcribe_nabeh", nabeh)
    monkeypatch.setattr(config, "STT_PROVIDER", "auto")
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "NABEH_API_KEY", "x")
    assert await providers.transcribe(UTTERANCE) == used


async def test_both_failing_is_an_error(both):
    both.update(nabeh=(500, 0.0), groq=(500, 0.0))
    with pytest.raises(httpx.HTTPStatusError):
        await providers.transcribe(UTTERANCE)


async def test_without_a_groq_key_nabeh_listens_alone(both, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    both.update(groq=("Who owns the company?", "English", 0.0))
    assert await providers.transcribe(UTTERANCE) == "نعم"
    assert "whisper" not in config.stt_model()


@pytest.mark.parametrize(
    ("heard", "shown"),
    [
        ("@@@فراغ", ""), ("@@@ضوضاء", ""),
        ("Who is the CEO of Aladdin?", "Who is the CEO of Alat?"),
        ("What does Allah do?", "What does Alat do?"), ("God willing, inshallah", "God willing, inshallah"),
        ("وش مشروعكم مع لونوفو", "وش مشروعكم مع لينوفو"),
        ("متى يخلص مصنع المصاحف", "متى يخلص مصنع المصاعد"),
        ("no no no no", "no no no no"),
    ],
)
def test_transcripts_are_tidied(heard, shown):
    assert providers._tidy_transcript(heard) == shown


# ── what counts as speech ────────────────────────────────────────────────


@pytest.mark.parametrize("text", ["لا", "لا.", "no", "No.", "Ok"])
def test_a_one_word_answer_is_heard(text):
    assert not providers.looks_hallucinated(text, 0.6)


@pytest.mark.parametrize("text", ["", ".", "x", "شكرا للمشاهدة"])
def test_noise_is_not(text):
    assert providers.looks_hallucinated(text, 0.6)
