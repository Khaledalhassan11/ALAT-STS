// @ts-check
/** The call page, and the widget: the same page in a narrow frame. */

import { useCallback, useEffect, useMemo, useState } from "react";

import { Conversation } from "./components/Conversation.jsx";
import { Icon } from "./components/Icon.jsx";
import { Mark } from "./components/Mark.jsx";
import { Settings } from "./components/Settings.jsx";
import { TEXT, initialLanguage, read, write } from "./lib/i18n.js";
import { isLive, useCall } from "./lib/useCall.js";

const EMBEDDED = new URLSearchParams(location.search).has("embed");

function savedSettings() {
  const gate = Number(read("alat.gate", "-50"));
  return {
    voice: read("alat.voice", ""),
    micId: read("alat.mic", ""),
    speakerId: read("alat.speaker", ""),
    gateDb: Number.isFinite(gate) ? Math.min(-10, Math.max(-66, gate)) : -50,
  };
}

export default function App() {
  const [language, setLanguage] = useState(initialLanguage);
  const [config, setConfig] = useState(/** @type {any} */ (null));
  const [unreachable, setUnreachable] = useState(false);
  const [settings, setSettings] = useState(savedSettings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const call = useCall();

  const t = TEXT[language];
  const live = isLive(call.state);
  const busy = call.state === "connecting" || !config;

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = t.dir;
    document.title = t.title;
  }, [language, t]);

  useEffect(() => {
    fetch("/api/config")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((c) => {
        setConfig(c);
        setLanguage(initialLanguage(c.default_language));
        setSettings((s) => (c.voices.some((/** @type {any} */ v) => v.id === s.voice) ? s : { ...s, voice: c.default_voice }));
      })
      .catch(() => setUnreachable(true));
  }, []);

  const voice = useMemo(() => config?.voices.find((/** @type {any} */ v) => v.id === settings.voice), [config, settings.voice]);
  const name = voice?.[language] || "";

  const changeSettings = (/** @type {any} */ patch) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    // Only a voice the visitor picked: otherwise the server's choice applies.
    if (patch.voice) write("alat.voice", patch.voice);
    write("alat.mic", next.micId);
    write("alat.speaker", next.speakerId);
    write("alat.gate", String(next.gateDb));
    call.apply(next, language);
  };

  const switchLanguage = () => {
    const next = language === "ar" ? "en" : "ar";
    setLanguage(next);
    write("alat.language", next);
    call.apply(settings, next);
  };

  const ask = useCallback(
    (/** @type {string} */ text) => {
      if (live) call.sendText(text);
      else void call.start({ settings, language, firstMessage: text });
    },
    [call, language, live, settings],
  );

  const begin = () => void call.start({ settings, language });

  let status = "";
  if (live || call.state === "connecting") {
    const key = call.state === "listening" && call.micBlocked ? "typing" : call.state === "listening" && call.muted ? "muted" : call.state;
    status = /** @type {any} */ (t.state)[key](name, voice?.gender === "f");
  } else if (call.state === "ended") {
    status = /** @type {any} */ (t.ended)[call.endedReason] || t.ended.visitor;
  }

  const notice = unreachable
    ? t.errors.unreachable
    : config?.missing_keys.length
      ? t.missingKeys(config.missing_keys.join(", "))
      : call.state === "error"
        ? /** @type {any} */ (t.errors)[call.error] || t.errors.unreachable
        : call.voiceFailed && live
          ? /** @type {any} */ (t.voiceFailed)[call.voiceFailed]
          : call.micBlocked && live
            ? t.micBlocked
            : "";

  const resting = call.state === "idle" || call.state === "error" || call.state === "ended";

  return (
    <div className="flex h-full flex-col lg:flex-row">
      <section className="flex flex-col px-5 pb-5 pt-4 sm:px-8 lg:h-full lg:w-[46%] lg:pb-7 lg:pt-6">
        <header className="flex items-center gap-1">
          <img src="/brand/alat-logo.svg" alt="Alat" className="me-auto h-5 lg:h-6" />
          <button type="button" onClick={switchLanguage} lang={language === "ar" ? "en" : "ar"} className="min-h-11 px-3 text-[15px] hover:text-teal">
            {t.switchTo}
          </button>
          <button type="button" onClick={() => setSettingsOpen(true)} aria-label={t.settings} title={t.settings} className="grid h-11 w-11 place-items-center hover:text-teal">
            <Icon name="settings" />
          </button>
          {config?.can_review && !EMBEDDED && (
            <a href="/dashboard" aria-label={t.dashboard} title={t.dashboard} className="grid h-11 w-11 place-items-center hover:text-teal">
              <Icon name="dashboard" />
            </a>
          )}
          {config?.signed_in && !EMBEDDED && (
            <button
              type="button"
              aria-label={t.signOut}
              title={t.signOut}
              className="grid h-11 w-11 place-items-center hover:text-teal"
              onClick={() => void fetch("/api/logout", { method: "POST" }).finally(() => location.reload())}
            >
              <Icon name="signOut" className="h-5 w-5 rtl:-scale-x-100" />
            </button>
          )}
        </header>

        <div className="start flex flex-1 flex-col items-center justify-center gap-4 text-center lg:gap-6">
          {/* A pointer may press the mark as well; the labelled button below is
              the one keyboards and screen readers get. */}
          <div onClick={resting && !busy ? begin : undefined} className={resting && !busy ? "cursor-pointer" : ""}>
            <Mark
              state={call.state}
              className={`lg:h-[min(38vw,44vh)] ${resting ? "h-[min(46vw,21vh)]" : "h-[min(40vw,18vh)]"}`}
            />
          </div>

          <div className="max-w-md">
            {status ? (
              <p role="status" className="text-[19px] font-medium lg:text-[24px]">{status}</p>
            ) : (
              <>
                <h1 className="text-[24px] font-medium leading-tight lg:text-[34px]">{t.title}</h1>
                <p className="mt-2 text-pretty text-[15px] text-mist lg:text-[17px]">{t.intro}</p>
              </>
            )}
          </div>

          {resting && (
            <button type="button" onClick={begin} disabled={busy} className="btn-primary disabled:opacity-60">
              {call.state === "ended" ? t.again : t.start}
            </button>
          )}
          {live && (
            <div className="flex gap-2">
              {!call.micBlocked && (
                <button type="button" onClick={call.toggleMute} aria-pressed={call.muted} className="btn">
                  <Icon name={call.muted ? "micOff" : "mic"} />
                  {call.muted ? t.unmute : t.mute}
                </button>
              )}
              <button type="button" onClick={call.hangUp} className="btn">
                <Icon name="end" />
                {t.end}
              </button>
            </div>
          )}

          {notice && (
            <p role="alert" className="max-w-md border-s-2 border-sand ps-3 text-start text-[15px] text-sand">{notice}</p>
          )}
        </div>

        <footer className="mt-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-[14px] text-mist">
          {config?.recording && <p>{t.recorded}</p>}
          {!EMBEDDED && (
            <p dir="ltr" className="ms-auto hidden items-center gap-2 lg:flex">
              Built by <img src="/brand/nabeh-logo.png" alt="Nabeh" className="h-4" /> a Masterworks Company
            </p>
          )}
        </footer>
      </section>

      <Conversation messages={call.messages} name={name} t={t} disabled={busy} onAsk={ask} />

      <Settings
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        onChange={changeSettings}
        voices={config?.voices || []}
        language={language}
        t={t}
      />
    </div>
  );
}
