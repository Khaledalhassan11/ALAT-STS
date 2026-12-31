// @ts-check
/** The conversation, as React state. Audio levels are not in it: see level-meter.js. */

import { useCallback, useEffect, useRef, useState } from "react";

import { VoiceClient } from "../voice/voice-client.js";

/**
 * @typedef {"idle" | "connecting" | "listening" | "user-speaking" | "processing"
 *   | "ai-speaking" | "ended" | "error"} CallState
 *
 * @typedef {Object} Message
 * @property {string} key
 * @property {"visitor" | "assistant"} role
 * @property {string} text
 * @property {{ id: string, title: string, detail: string, url: string }} [card]
 * @property {boolean} [interrupted]
 */

const GATE_OFF = -66;

/** @param {CallState} state */
export function isLive(state) {
  return state === "listening" || state === "user-speaking" || state === "processing" || state === "ai-speaking";
}

/** @param {number} db */
const gate = (db) => ({ enabled: db > GATE_OFF, thresholdDb: db });

export function useCall() {
  const [state, setState] = useState(/** @type {CallState} */ ("idle"));
  const [messages, setMessages] = useState(/** @type {Message[]} */ ([]));
  // Codes, not sentences: the page says them in its own language.
  const [error, setError] = useState("");
  const [micBlocked, setMicBlocked] = useState(false);
  // "" while the voice works, else why it does not: "browser" or "server".
  const [voiceFailed, setVoiceFailed] = useState("");
  const [endedReason, setEndedReason] = useState("");
  const [muted, setMuted] = useState(false);

  const client = useRef(/** @type {VoiceClient | null} */ (null));
  const mic = useRef(/** @type {MediaStream | null} */ (null));
  const hangUpTimer = useRef(0);
  const typed = useRef(0);
  // The conversation on the line, and the one to pick up if the line is lost.
  const session = useRef("");
  const lost = useRef("");

  /** @param {string} key @param {Partial<Message>} patch */
  const upsert = useCallback((key, patch) => {
    setMessages((all) => {
      const at = all.findIndex((m) => m.key === key);
      if (at < 0) return [...all, /** @type {Message} */ ({ key, role: "assistant", text: "", ...patch })];
      return all.map((m, i) => (i === at ? { ...m, ...patch } : m));
    });
  }, []);

  const teardown = useCallback(() => {
    clearTimeout(hangUpTimer.current);
    void client.current?.close();
    client.current = null;
    mic.current?.getTracks().forEach((track) => track.stop());
    mic.current = null;
    setMuted(false);
  }, []);

  const addTyped = useCallback(
    (/** @type {string} */ text) => upsert(`typed-${++typed.current}`, { role: "visitor", text }),
    [upsert],
  );

  const start = useCallback(
    /** @param {{ settings: any, language: string, firstMessage?: string }} options */
    async ({ settings, language, firstMessage = "" }) => {
      teardown();
      const resume = lost.current;
      lost.current = "";
      if (!resume) setMessages([]);
      setError("");
      setVoiceFailed("");
      setMicBlocked(false);
      setEndedReason("");
      setState("connecting");
      if (firstMessage) addTyped(firstMessage);

      // Created inside the click: iOS refuses to start sound any later.
      const audioContext = new AudioContext({ latencyHint: "interactive" });
      void audioContext.resume().catch(() => {});

      // Without a microphone the visitor can still type and hear the answers,
      // so a refusal gets a silent stream rather than a dead end.
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            ...(settings.micId ? { deviceId: { ideal: settings.micId } } : {}),
          },
        });
      } catch (err) {
        console.warn("[call] no microphone:", err);
        stream = audioContext.createMediaStreamDestination().stream;
        setMicBlocked(true);
      }
      mic.current = stream;

      const scheme = location.protocol === "https:" ? "wss" : "ws";
      const line = new VoiceClient({
        url: `${scheme}://${location.host}/v1/realtime${resume ? `?resume=${encodeURIComponent(resume)}` : ""}`,
        voice: settings.voice,
        language,
        audioContext,
        micStream: stream,
        firstMessage,
        speakerId: settings.speakerId,
        gate: gate(settings.gateDb),
      });
      client.current = line;
      const on = (/** @type {string} */ type, /** @type {(detail: any) => void} */ fn) =>
        line.addEventListener(type, (e) => {
          if (client.current === line) fn(/** @type {CustomEvent} */ (e).detail);
        });

      on("session", ({ id, resumed }) => {
        session.current = id;
        // The server has let the old conversation go: do not show one it has forgotten.
        if (resume && !resumed) setMessages((all) => (firstMessage ? all.slice(-1) : []));
      });
      on("status", ({ status }) => {
        setState(status === "connected" ? "listening" : status);
        if (status === "ai-speaking") setVoiceFailed(""); // It is being heard again.
      });
      on("transcript", ({ role, text, key }) => {
        upsert(key, { role: role === "user" ? "visitor" : "assistant", text });
      });
      on("card", ({ key, card }) => upsert(key, { card }));
      on("response-finished", ({ key, status }) => {
        if (status === "cancelled") {
          setMessages((all) => all.map((m) => (m.key === key ? { ...m, interrupted: true } : m)));
        }
      });
      on("voice-error", ({ reason }) => setVoiceFailed(reason === "browser" ? "browser" : "server"));
      // The goodbye is still in the visitor's ear when this arrives. Speaking
      // over it means they have more to say, and keeps the line open.
      on("call-ended", ({ reason, drainMs }) => {
        hangUpTimer.current = window.setTimeout(() => {
          teardown();
          setEndedReason(reason);
          setState("ended");
        }, drainMs + 700);
      });
      on("user-turn-started", () => clearTimeout(hangUpTimer.current));
      on("error", ({ code }) => {
        if (code === "dropped") lost.current = session.current;
        teardown();
        setError(code);
        setState("error");
      });

      try {
        await line.connect();
      } catch (err) {
        if (client.current !== line) return;
        console.warn("[call] could not connect:", err);
        lost.current = resume; // Still worth picking up on the next try.
        teardown();
        setError(/** @type {any} */ (err).code || "unreachable");
        setState("error");
      }
    },
    [addTyped, teardown, upsert],
  );

  const hangUp = useCallback(() => {
    teardown();
    setState("ended");
    setEndedReason("visitor");
  }, [teardown]);

  const sendText = useCallback(
    (/** @type {string} */ text) => {
      clearTimeout(hangUpTimer.current);
      addTyped(text);
      client.current?.sendText(text);
    },
    [addTyped],
  );

  const toggleMute = useCallback(() => {
    setMuted((was) => {
      client.current?.setMuted(!was);
      return !was;
    });
  }, []);

  /** Voice, language, speaker and gate can change mid-call; a new microphone waits for the next. */
  const apply = useCallback((/** @type {any} */ settings, /** @type {string} */ language) => {
    client.current?.updateSession({ voice: settings.voice, language });
    client.current?.setGate(gate(settings.gateDb));
    void client.current?.setSpeaker(settings.speakerId || "");
  }, []);

  // A page closed mid-call should not leave the microphone on.
  useEffect(() => teardown, [teardown]);

  return {
    state, messages, error, micBlocked, voiceFailed, endedReason, muted,
    start, hangUp, sendText, toggleMute, apply,
  };
}
