// @ts-check
/** The written side of the conversation: what was said, the pages Alat put up,
 *  and a line to type on. */

import { useEffect, useRef, useState } from "react";

import { Icon } from "./Icon.jsx";
import { Chevron } from "./Mark.jsx";

/** @param {{ card: NonNullable<import("../lib/useCall.js").Message["card"]>, t: any }} props */
function PageCard({ card, t }) {
  return (
    <a
      href={card.url}
      target="_blank"
      rel="noopener"
      className="mt-3 flex items-center gap-4 rounded-control bg-ink px-4 py-3.5 text-paper transition-colors hover:bg-deep"
    >
      <span className="min-w-0 flex-1">
        <span className="block font-medium">{card.title}</span>
        <span className="block text-[14px] text-mist">{card.detail}</span>
      </span>
      <span className="flex items-center gap-2 whitespace-nowrap text-[14px] text-teal">
        {t.openPage}
        <Icon name="external" className="h-4 w-4 rtl:-scale-x-100" />
        <span className="sr-only">({t.newTab})</span>
      </span>
    </a>
  );
}

/** Arabic or Latin, by which letters lead. @param {string} text */
const directionOf = (text) => (/[\u0621-\u064a]/.test(text) && !/^[^\u0621-\u064a]*[A-Za-z]{3}/.test(text) ? "rtl" : "ltr");

/**
 * @param {{ messages: import("../lib/useCall.js").Message[], name: string, t: any,
 *   disabled: boolean, onAsk: (text: string) => void }} props
 */
export function Conversation({ messages, name, t, disabled, onAsk }) {
  const [draft, setDraft] = useState("");
  const scroller = useRef(/** @type {HTMLDivElement | null} */ (null));
  const last = messages.at(-1);

  // Follow the conversation as it grows, unless the visitor has scrolled back.
  useEffect(() => {
    const box = scroller.current;
    if (box && messages.length && box.scrollHeight - box.scrollTop - box.clientHeight < 240) box.scrollTop = box.scrollHeight;
  }, [messages.length, last?.text, last?.card]);

  return (
    <section aria-label={t.conversation} className="on-paper flex min-h-0 flex-1 flex-col bg-paper text-ink">
      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-10 lg:py-10">
        {messages.length === 0 ? (
          <div className="mx-auto max-w-xl">
            <h2 className="mb-2 text-[17px] font-medium text-slate">{t.tryAsking}</h2>
            <ul>
              {t.suggestions.map((/** @type {string} */ question) => (
                <li key={question} className="border-b border-rule last:border-0">
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => onAsk(question)}
                    className="w-full py-3.5 text-start text-[19px] leading-snug transition-colors hover:text-teal-deep disabled:opacity-50"
                  >
                    {question}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <ol className="mx-auto max-w-xl space-y-6" aria-live="polite">
            {messages.map((m) =>
              m.role === "visitor" ? (
                <li key={m.key} className="flex justify-end ps-12">
                  <p dir={directionOf(m.text)} className="rounded-control bg-[#ece0c4] px-4 py-2.5">
                    <span className="sr-only">{t.you}: </span>
                    {m.text}
                  </p>
                </li>
              ) : (
                <li key={m.key} className="flex gap-3">
                  <Chevron className="mt-[0.55em] h-3.5 w-5 shrink-0 text-teal-deep" />
                  <div className="min-w-0 flex-1">
                    <p dir={directionOf(m.text)} className="text-start text-[17px]">
                      <span className="sr-only">{name}: </span>
                      {m.text}
                    </p>
                    {m.interrupted && <p className="text-[14px] text-slate">{t.interrupted}</p>}
                    {m.card && <PageCard card={m.card} t={t} />}
                  </div>
                </li>
              ),
            )}
          </ol>
        )}
      </div>

      <form
        className="border-t border-rule bg-white px-5 py-3 sm:px-10"
        onSubmit={(e) => {
          e.preventDefault();
          const text = draft.trim();
          if (!text || disabled) return;
          setDraft("");
          onAsk(text);
        }}
      >
        <div className="mx-auto flex max-w-xl gap-2">
          <input
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            maxLength={600}
            dir="auto"
            aria-label={t.askLabel}
            placeholder={t.askLabel}
            className="field min-h-11 flex-1 placeholder:text-slate"
          />
          <button
            type="submit"
            disabled={!draft.trim() || disabled}
            className="min-h-11 rounded-control bg-ink px-5 text-[15px] font-medium text-paper transition-colors hover:bg-deep disabled:opacity-40"
          >
            {t.send}
          </button>
        </div>
      </form>
    </section>
  );
}
