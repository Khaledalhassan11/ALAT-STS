"""A stand-in for Wittify's streaming socket, over a real one.

`ready` once, then `start`, binary PCM at 48 kHz and `end` for each line, one
line at a time; a cancel counts only for the line being generated. A key it
does not know is refused at the handshake with a bare 403, as the service does.
"""

from __future__ import annotations

import asyncio
import json
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

RATE = 48_000
CHUNK = 4801 * 2 + 1  # An odd number of bytes: a frame may end half way through a sample.
TONE_HZ = 440


class FakeWittify:
    def __init__(self, *, key="test-key", seconds_per_char=0.03, pace=0.002, drop_lines=(), silent=False):
        self.key, self.seconds_per_char, self.pace = key, seconds_per_char, pace
        self.drop_lines = set(drop_lines)  # Hangs up when asked for these, counting from 1.
        self.silent = silent  # Says it is ready and then nothing.
        self.requests: list[dict] = []
        self.cancelled: list[str] = []
        self.connections = self.refused = 0
        self._sockets: set = set()

    async def __aenter__(self):
        self._server = await serve(self._serve, "127.0.0.1", 0, process_request=self._gate)
        self.url = f"ws://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/tts"
        return self

    async def __aexit__(self, *_exc):
        self._server.close()
        await self._server.wait_closed()

    def _gate(self, ws, request):
        given = parse_qs(urlsplit(request.path).query).get("api_key", [request.headers.get("X-API-Key")])[0]
        if given != self.key:
            self.refused += 1
            return ws.respond(HTTPStatus.FORBIDDEN, "")

    def hang_up(self) -> None:
        """Every open line dies at once, without a goodbye."""
        for ws in self._sockets:
            ws.transport.abort()

    async def _serve(self, ws):
        self.connections += 1
        self._sockets.add(ws)
        await ws.send(json.dumps({"type": "ready", "sample_rate": RATE, "encoding": "pcm_s16le"}))
        lines: asyncio.Queue = asyncio.Queue()
        now = {"id": None, "stop": False}

        async def generate():
            while True:
                request = await lines.get()
                rid = request["request_id"]
                now.update(id=rid, stop=False)
                await ws.send(json.dumps({"type": "start", "request_id": rid, "sample_rate": RATE}))
                count = int(RATE * self.seconds_per_char * len(request["text"]))
                pcm = (8000 * np.sin(2 * np.pi * TONE_HZ * np.arange(count) / RATE)).astype("<i2").tobytes()
                for i in range(0, len(pcm), CHUNK):
                    if now["stop"]:
                        break
                    await ws.send(pcm[i : i + CHUNK])
                    await asyncio.sleep(self.pace)
                await ws.send(json.dumps({"type": "end", "request_id": rid, "cancelled": now["stop"]}))
                now["id"] = None

        worker = asyncio.create_task(generate())
        try:
            async for raw in ws:
                message = json.loads(raw)
                if message["type"] == "synthesize":
                    self.requests.append(message)
                    if len(self.requests) in self.drop_lines:
                        await ws.close(1011)
                    elif not self.silent:
                        await lines.put(message)
                elif message["type"] == "cancel" and message["request_id"] == now["id"]:
                    now["stop"] = True
                    self.cancelled.append(message["request_id"])
        except ConnectionClosed:
            pass
        finally:
            worker.cancel()
            self._sockets.discard(ws)
