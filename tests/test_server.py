"""Who may open what: the call page may be public, the recordings never are."""

from __future__ import annotations

import os

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from alat import config, providers, recording, server

from .conftest import silent_pcm


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    async def synthesize(text, voice=None, on_audio=None, link=None):
        pcm = silent_pcm(0.1)
        if on_audio:
            await on_audio(pcm)
        return pcm

    monkeypatch.setattr(providers, "synthesize", synthesize)


def visitor(host: str = "203.0.113.9") -> TestClient:
    return TestClient(server.app, client=(host, 5000))


def test_without_a_passcode_the_dashboard_answers_only_on_this_computer():
    assert visitor("127.0.0.1").get("/api/dashboard/calls").status_code == 200
    assert visitor().get("/api/dashboard/calls").status_code == 401
    assert visitor().get("/dashboard").status_code == 403
    # Behind a hosting platform every visitor looks local.
    proxied = visitor("127.0.0.1").get("/api/dashboard/calls", headers={"X-Forwarded-For": "127.0.0.1"})
    assert proxied.status_code == 401
    assert visitor().get("/api/config").status_code == 200


def test_a_passcode_closes_everything_until_it_is_given(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    monkeypatch.setattr(server.asyncio, "sleep", _instant)
    guest = visitor("127.0.0.1")
    assert guest.get("/").status_code == 401
    assert guest.get("/api/config").status_code == 401
    assert guest.post("/api/login", json={"passcode": "wrong"}).status_code == 401
    assert guest.post("/api/login", json={"passcode": "right"}).status_code == 200
    assert guest.get("/api/dashboard/calls").status_code == 200
    # Changing the passcode ends every session.
    monkeypatch.setattr(config, "APP_PASSCODE", "new")
    assert guest.get("/api/config").status_code == 401


async def _instant(_seconds):
    return None


def test_public_calls_do_not_make_the_recordings_public(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    monkeypatch.setattr(config, "PUBLIC_CALLS", True)
    guest = visitor()
    assert guest.get("/api/config").json()["can_review"] is False
    assert guest.get("/api/dashboard/calls").status_code == 401
    assert guest.get("/api/dashboard/calls/x/audio").status_code == 401
    assert guest.get("/dashboard").status_code == 401


def test_a_forged_or_expired_cookie_is_refused(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSCODE", "right")
    assert not server._token_valid("9999999999.forged")
    assert not server._token_valid("")
    monkeypatch.setattr(config, "APP_SESSION_TTL_S", -1)
    assert not server._token_valid(server._issue_token())


def test_only_named_sites_may_frame_the_page_and_none_the_dashboard(monkeypatch):
    monkeypatch.setattr(config, "EMBED_ORIGINS", ("https://alat.com",))
    here = visitor("127.0.0.1")
    assert here.get("/api/config").headers["content-security-policy"] == "frame-ancestors 'self' https://alat.com"
    assert here.get("/dashboard").headers["content-security-policy"] == "frame-ancestors 'none'"


def test_a_recording_cannot_be_reached_by_path(tmp_path):
    (recording.storage_dir() / "sess_1.wav").write_bytes(b"RIFF")
    (tmp_path / "secret.wav").write_bytes(b"RIFF")
    here = visitor("127.0.0.1")
    assert here.get("/api/dashboard/calls/sess_1/audio").status_code == 200
    assert here.get("/api/dashboard/calls/..%2Fsecret/audio").status_code == 404
    assert here.get("/api/dashboard/calls/%2e%2e%5csecret/audio").status_code == 404


def test_the_socket_answers_its_own_page_only():
    client = visitor()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/realtime", headers={"origin": "https://elsewhere.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/v1/realtime", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {"language": "en"}})
        assert ws.receive_json()["session"]["language"] == "en"
        ws.send_json({"type": "response.create"})
        kinds = []
        while "response.done" not in kinds:
            kinds.append(ws.receive_json()["type"])
        assert "response.output_audio.delta" in kinds


def test_one_call_too_many_is_told_so(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONCURRENT_CALLS", 1)
    client = visitor()
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        with client.websocket_connect("/v1/realtime") as second:
            with pytest.raises(WebSocketDisconnect) as refused:
                second.receive_json()
    assert refused.value.code == 4429


def test_the_oldest_recordings_make_room_for_new_ones(monkeypatch):
    folder = recording.storage_dir()
    for age, call_id in enumerate(("new", "middle", "old")):
        for suffix, size in ((".wav", 600 * 1024), (".json", 10)):
            path = folder / f"{call_id}{suffix}"
            path.write_bytes(b"0" * size)
            os.utime(path, (1_000_000 - age, 1_000_000 - age))

    def kept() -> list[str]:
        return sorted(path.name for path in folder.iterdir())

    everything = kept()
    recording._make_room(folder, "new")  # No limit is set, so nothing goes.
    assert kept() == everything
    monkeypatch.setattr(config, "RECORDINGS_MAX_MB", 1)
    recording._make_room(folder, "old")  # The call just written always stays.
    assert kept() == ["old.json", "old.wav"]
