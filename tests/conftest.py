"""Shared fixtures. The tests never touch the network, the developer's .env
settings or their recordings."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alat import config, providers  # noqa: E402


@pytest.fixture(autouse=True)
def _pinned_environment(monkeypatch, tmp_path):
    for key in ("GROQ_API_KEY", "NABEH_API_KEY", "WITTIFY_TTS_API_KEY", "WITTIFY_BROWSER_API_KEY", "WITTIFY_ASR_API_KEY"):
        monkeypatch.setattr(config, key, "test-key")
    monkeypatch.setattr(config, "WITTIFY_VIA", "server")
    monkeypatch.setattr(config, "RECORDING_ENABLED", False)
    monkeypatch.setattr(config, "RECORDINGS_DIR", str(tmp_path / "recordings"))
    monkeypatch.setattr(config, "TTS_VOICE", config.DEFAULT_TTS_VOICE)
    monkeypatch.setattr(config, "STT_PROVIDER", config.DEFAULT_STT_PROVIDER)
    monkeypatch.setattr(config, "DEFAULT_LANGUAGE", "ar")
    monkeypatch.setattr(config, "APP_PASSCODE", "")
    monkeypatch.setattr(config, "PUBLIC_CALLS", False)
    monkeypatch.setattr(config, "EMBED_ORIGINS", ())
    # A failure one test provoked is not the next test's to see.
    monkeypatch.setattr(providers, "last_tts_error", "")
    monkeypatch.setattr(providers, "_benched", {})
    monkeypatch.setattr(providers, "_stt_benched", {})


def silent_pcm(seconds: float = 0.2) -> np.ndarray:
    return np.zeros(int(config.OUTPUT_SAMPLE_RATE * seconds), dtype=np.int16)
