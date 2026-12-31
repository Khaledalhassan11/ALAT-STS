// @ts-check
/**
 * One conversation with the assistant: the socket, the microphone and the
 * speaker, behind a handful of events.
 *
 * Speaks the subset of the OpenAI Realtime protocol that alat/realtime.py
 * implements. Audio is PCM16 mono at 16 kHz in both directions, captured and
 * played by the two worklets in public/worklets.
 *
 * Events:
 *   status             { status }  connected | user-speaking | processing | ai-speaking
 *   transcript         { role, text, key }  text is everything said so far in that turn
 *   response-finished  { key, status }
 *   card               { key, card }  a page of alat.com to show
 *   call-ended         { reason, drainMs }
 *   voice-error        { message, reason }  the reply arrives as text only;
 *                      reason is "browser" when this page could not reach the voice service
 *   error              { code }  the line is gone; close() has not been called
 */

import { base64FromArrayBuffer, base64ToBytes } from "./codec.js";
import { FFT_SIZE, LevelMeter } from "./level-meter.js";
import { WittifyRelay } from "./wittify-relay.js";

const SAMPLE_RATE = 16000;
const MIC_CHUNK_MS = 40;
const WORKLETS = "/worklets/";

export class VoiceClient extends EventTarget {
  /**
   * @param {{ url: string, voice: string, language: string, audioContext: AudioContext,
   *   micStream: MediaStream, firstMessage?: string, speakerId?: string,
   *   gate: { enabled: boolean, thresholdDb: number } }} options
   */
  constructor(options) {
    super();
    this.options = options;
    this._ctx = options.audioContext;
    /** @type {WebSocket | null} */
    this._ws = null;
    this._status = "connecting";
    this._ready = false;
    this._muted = false;
    this._closed = false;
    // Speech arrives faster than it plays, so a reply is over when the
    // speaker has run dry, not when the server says it has sent it all.
    this._playing = false;
    this._playsUntil = 0;
    this._replyOpen = false;
    this._drainTimer = 0;
    /** @type {Map<string, string>} */
    this._said = new Map();
    // The voice service answers only inside Saudi Arabia. When the server is
    // elsewhere it asks this page to hold the connection for it.
    this._wittify = new WittifyRelay((event) => this._send(event));
  }

  /** Resolves once the line is open and audio flows both ways. */
  async connect() {
    await Promise.all([this._setupAudio(), this._openSocket()]);
  }

  // ── audio ──────────────────────────────────────────────────────────────

  async _setupAudio() {
    const ctx = this._ctx;
    if (ctx.state === "suspended") await ctx.resume().catch(() => {});
    await Promise.all([
      ctx.audioWorklet.addModule(`${WORKLETS}mic-capture.js`),
      ctx.audioWorklet.addModule(`${WORKLETS}audio-playback.js`),
    ]);
    if (this._closed) return;

    const capture = new AudioWorkletNode(ctx, "mic-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
      processorOptions: { chunkMs: MIC_CHUNK_MS },
    });
    capture.port.onmessage = (e) => {
      if (e.data instanceof ArrayBuffer) this._onMicChunk(e.data);
    };
    capture.port.postMessage({ kind: "gate", ...this.options.gate });
    this._capture = capture;

    const mic = ctx.createMediaStreamSource(this.options.micStream);
    mic.connect(capture);
    const micMeter = ctx.createAnalyser();
    micMeter.fftSize = FFT_SIZE;
    micMeter.smoothingTimeConstant = 0;
    mic.connect(micMeter);

    const playback = new AudioWorkletNode(ctx, "audio-playback", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    playback.port.postMessage({ kind: "config", inputRate: SAMPLE_RATE });
    playback.port.onmessage = (e) => {
      if (e.data?.kind === "underrun") this._onSpeakerDry();
    };
    const outMeter = ctx.createAnalyser();
    outMeter.fftSize = FFT_SIZE;
    outMeter.smoothingTimeConstant = 0.3;
    playback.connect(outMeter);
    outMeter.connect(ctx.destination);
    this._playback = playback;

    await this.setSpeaker(this.options.speakerId || "");
    this._meter = new LevelMeter(micMeter, outMeter, () => this._playing);
    this._meter.start();
  }

  /** @param {string} deviceId */
  async setSpeaker(deviceId) {
    const ctx = /** @type {any} */ (this._ctx);
    if (typeof ctx.setSinkId !== "function") return;
    await ctx.setSinkId(deviceId).catch((/** @type {unknown} */ err) => console.warn("[voice] speaker:", err));
  }

  /** @param {{ enabled: boolean, thresholdDb: number }} gate */
  setGate(gate) {
    this._capture?.port.postMessage({ kind: "gate", ...gate });
  }

  /** @param {boolean} muted */
  setMuted(muted) {
    this._muted = muted;
  }

  /** @param {ArrayBuffer} pcm */
  _onMicChunk(pcm) {
    if (!this._ready || this._muted) return;
    this._send({ type: "input_audio_buffer.append", audio: base64FromArrayBuffer(pcm) });
  }

  /** @param {string} b64 */
  _play(b64) {
    if (!this._playback || !b64) return;
    const bytes = base64ToBytes(b64);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const samples = new Float32Array(bytes.byteLength / 2);
    for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 0x8000;
    this._playing = true;
    this._playsUntil = Math.max(performance.now(), this._playsUntil) + (samples.length / SAMPLE_RATE) * 1000;
    this._playback.port.postMessage({ kind: "audio", samples }, [samples.buffer]);
    this._setStatus("ai-speaking");
  }

  /** Go quiet now, dropping whatever has not been heard yet. */
  _hush() {
    this._playback?.port.postMessage({ kind: "clear" });
    this._playing = false;
    this._playsUntil = 0;
    clearTimeout(this._drainTimer);
  }

  _onSpeakerDry() {
    this._playing = false;
    if (!this._replyOpen && this._status === "ai-speaking") this._setStatus("connected");
  }

  // ── socket ─────────────────────────────────────────────────────────────

  _openSocket() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.options.url);
      this._ws = ws;
      let open = false;
      ws.onopen = () => {
        open = true;
        resolve(undefined);
      };
      ws.onmessage = (e) => this._onEvent(JSON.parse(e.data));
      ws.onclose = (e) => {
        if (this._closed) return;
        const code = { 4401: "not-allowed", 4429: "busy" }[e.code] || (open ? "dropped" : "unreachable");
        const error = Object.assign(new Error(code), { code });
        if (open) this._emit("error", { code });
        else reject(error);
      };
    });
  }

  /** @param {any} event */
  _onEvent(event) {
    if (this._wittify.handle(event)) return;
    const key = event.response_id || event.response?.id || event.item_id || "";
    switch (event.type) {
      case "session.created":
        this._emit("session", { id: event.session?.id || "", resumed: Boolean(event.session?.resumed) });
        this._send({
          type: "session.update",
          session: { language: this.options.language, audio: { output: { voice: this.options.voice } } },
        });
        this._ready = true;
        this._setStatus("connected");
        // A visitor who arrives with a question gets an answer, not a greeting.
        if (this.options.firstMessage) this.sendText(this.options.firstMessage);
        else this._send({ type: "response.create" });
        break;

      case "input_audio_buffer.speech_started":
        this._hush();
        this._emit("user-turn-started", {});
        this._setStatus("user-speaking");
        break;

      case "input_audio_buffer.speech_stopped":
        if (this._status === "user-speaking") this._setStatus("processing");
        // Noise is dropped by the server without a word, so do not wait on it.
        clearTimeout(this._idleTimer);
        this._idleTimer = window.setTimeout(() => {
          if (this._status === "processing" && !this._replyOpen) this._setStatus("connected");
        }, 6000);
        break;

      case "conversation.item.input_audio_transcription.completed":
        if (event.transcript) this._emit("transcript", { role: "user", text: event.transcript, key });
        break;

      case "response.created":
        this._replyOpen = true;
        if (!this._playing) this._setStatus("processing");
        break;

      case "response.output_audio.delta":
        this._play(event.delta);
        break;

      case "response.output_audio_transcript.delta": {
        const text = (this._said.get(key) || "") + event.delta;
        this._said.set(key, text);
        this._emit("transcript", { role: "assistant", text, key });
        break;
      }

      case "alat.card.show":
        this._emit("card", { key, card: event.card });
        break;

      case "response.done": {
        this._replyOpen = false;
        this._said.delete(key);
        this._emit("response-finished", { key, status: event.response?.status || "completed" });
        if (!this._playing) {
          if (this._status !== "user-speaking") this._setStatus("connected");
          break;
        }
        // The speaker reports when it runs dry. If it never does (a browser
        // that suspended its audio), the clock does it instead.
        clearTimeout(this._drainTimer);
        this._drainTimer = window.setTimeout(
          () => this._onSpeakerDry(),
          Math.max(0, this._playsUntil - performance.now()) + 1500,
        );
        break;
      }

      case "alat.call.ended":
        this._emit("call-ended", { reason: event.reason || "", drainMs: Number(event.drain_ms) || 0 });
        break;

      case "error":
        console.warn("[voice] server:", event.error?.message);
        if (event.error?.code === "tts_error") {
          this._emit("voice-error", { message: event.error.message, reason: event.error.reason || "" });
        }
        break;
    }
  }

  /** Ask something in writing. It interrupts, as speaking does.
   *  @param {string} text */
  sendText(text) {
    this._hush();
    this._send({
      type: "conversation.item.create",
      item: { type: "message", role: "user", content: [{ type: "input_text", text }] },
    });
    this._send({ type: "response.create" });
    this._setStatus("processing");
  }

  /** @param {{ voice?: string, language?: string }} patch */
  updateSession({ voice, language }) {
    this._send({
      type: "session.update",
      session: { ...(language ? { language } : {}), ...(voice ? { audio: { output: { voice } } } : {}) },
    });
  }

  /** @param {Record<string, unknown>} event */
  _send(event) {
    if (this._ws?.readyState === WebSocket.OPEN) this._ws.send(JSON.stringify(event));
  }

  /** @param {string} status */
  _setStatus(status) {
    if (this._status === status || this._closed) return;
    this._status = status;
    this._emit("status", { status });
  }

  /** @param {string} type @param {object} detail */
  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  async close() {
    this._closed = true;
    this._wittify.close();
    clearTimeout(this._drainTimer);
    clearTimeout(this._idleTimer);
    this._meter?.stop();
    if (this._ws && this._ws.readyState <= WebSocket.OPEN) this._ws.close(1000, "done");
    this._ws = null;
    if (this._ctx.state !== "closed") await this._ctx.close().catch(() => {});
  }
}
