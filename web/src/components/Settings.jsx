// @ts-check
/** The assistant's voice, the audio devices and the noise gate. */

import { useEffect, useRef, useState } from "react";

const GATE_OFF = -66;

/**
 * @param {{ open: boolean, onClose: () => void, settings: any, onChange: (patch: any) => void,
 *   voices: { id: string, ar: string, en: string }[], language: "ar" | "en", t: any }} props
 */
export function Settings({ open, onClose, settings, onChange, voices, language, t }) {
  const ref = useRef(/** @type {HTMLDialogElement | null} */ (null));
  const [devices, setDevices] = useState(/** @type {MediaDeviceInfo[]} */ ([]));

  useEffect(() => {
    if (open) ref.current?.showModal();
    else ref.current?.close();
    // Devices only have names once the microphone has been allowed.
    if (open) navigator.mediaDevices?.enumerateDevices().then(setDevices).catch(() => {});
  }, [open]);

  const select = (/** @type {string} */ label, /** @type {string} */ kind, /** @type {string} */ field, hint = "") => (
    <label className="block">
      <span className="font-medium">{label}</span>
      <select className="field mt-1" value={settings[field]} onChange={(e) => onChange({ [field]: e.target.value })}>
        <option value="">{t.systemDefault}</option>
        {devices
          .filter((d) => d.kind === kind && d.deviceId && d.label)
          .map((d) => (
            <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
          ))}
      </select>
      {hint && <span className="text-[14px] text-slate">{hint}</span>}
    </label>
  );

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => e.target === ref.current && onClose()}
      aria-label={t.settings}
      className="on-paper m-auto w-[min(27rem,92vw)] rounded-control bg-paper p-0 text-ink backdrop:bg-ink/80"
    >
      <div className="space-y-6 p-6">
        <h2 className="text-[20px] font-medium">{t.settings}</h2>

        <fieldset>
          <legend className="font-medium">{t.voice}</legend>
          <div className="mt-2 flex flex-wrap gap-2">
            {voices.map((voice) => (
              <label
                key={voice.id}
                className="relative cursor-pointer rounded-control border border-[#9fb6c1] bg-white px-3 py-1.5 text-[15px]
                           has-checked:border-ink has-checked:bg-ink has-checked:text-paper
                           has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-teal-deep"
              >
                <input
                  type="radio"
                  name="voice"
                  className="absolute inset-0 cursor-pointer opacity-0"
                  checked={settings.voice === voice.id}
                  onChange={() => onChange({ voice: voice.id })}
                />
                {voice[language]}
              </label>
            ))}
          </div>
          <p className="mt-1.5 text-[14px] text-slate">{t.voiceHint}</p>
        </fieldset>

        {select(t.microphone, "audioinput", "micId", t.microphoneHint)}
        {select(t.speaker, "audiooutput", "speakerId")}

        <label className="block">
          <span className="flex justify-between">
            <span className="font-medium">{t.gate}</span>
            <span dir="ltr" className="tabular-nums text-slate">
              {settings.gateDb <= GATE_OFF ? t.gateOff : `${settings.gateDb} dB`}
            </span>
          </span>
          <input
            type="range"
            min={GATE_OFF}
            max={-10}
            value={settings.gateDb}
            onChange={(e) => onChange({ gateDb: Number(e.target.value) })}
            className="mt-2 w-full accent-teal-deep"
          />
          <span className="text-[14px] text-slate">{t.gateHint}</span>
        </label>

        <button
          type="button"
          onClick={onClose}
          className="min-h-11 w-full rounded-control bg-ink font-medium text-paper transition-colors hover:bg-deep"
        >
          {t.done}
        </button>
      </div>
    </dialog>
  );
}
