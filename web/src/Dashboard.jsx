// @ts-check
/** For the Alat team: what visitors wanted, and what the website could not tell them. */

import { useEffect, useMemo, useRef, useState } from "react";

import { Chevron } from "./components/Mark.jsx";
import { LABELS, aggregate, duration, filterCalls, outcomeOf } from "./lib/derive.js";

const NO_FILTERS = { days: "", visitor: "", outcome: "", search: "" };

/** Shape as well as colour, so an outcome survives a printout. */
const OUTCOME_MARK = {
  answered: { sign: "✓", colour: "text-teal-deep" },
  partly_answered: { sign: "◐", colour: "text-[#8a5a00]" },
  not_answered: { sign: "✕", colour: "text-bad" },
};

/** @param {{ call: any }} props */
function Outcome({ call }) {
  const key = outcomeOf(call);
  const mark = /** @type {any} */ (OUTCOME_MARK)[key];
  return (
    <span className="whitespace-nowrap">
      {mark && <span aria-hidden className={`me-1.5 inline-block w-4 text-center ${mark.colour}`}>{mark.sign}</span>}
      {/** @type {any} */ (LABELS.outcome)[key]}
    </span>
  );
}

const when = (/** @type {string} */ iso) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** @param {{ title: string, rows: { key: string, label: string, count: number }[] }} props */
function Bars({ title, rows }) {
  const most = rows[0]?.count || 1;
  return (
    <section>
      <h2 className="text-[19px] font-medium">{title}</h2>
      {rows.length === 0 && <p className="mt-2 text-slate">Nothing to show for this selection.</p>}
      <ul className="mt-3 space-y-2">
        {rows.map((row) => (
          <li key={row.key} className="grid grid-cols-[11rem_1fr] items-center gap-3 text-[15px]">
            <span>{row.label}</span>
            <span className="flex items-center gap-2">
              <span
                className="h-4 min-w-1 rounded-e-[4px] bg-teal-deep"
                style={{ width: `calc((100% - 2.5rem) * ${row.count / most})` }}
              />
              <span className="tabular-nums">{row.count}</span>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** @param {{ value: string, label: string }} props */
function Figure({ value, label }) {
  return (
    <div className="flex flex-col-reverse justify-end">
      <dt className="text-[15px] text-slate">{label}</dt>
      <dd className="text-[32px] font-medium leading-tight">{value}</dd>
    </div>
  );
}

/** @param {{ call: any, onClose: () => void }} props */
function Detail({ call, onClose }) {
  const audio = useRef(/** @type {HTMLAudioElement | null} */ (null));
  const dialog = useRef(/** @type {HTMLDialogElement | null} */ (null));
  const [noAudio, setNoAudio] = useState(false);
  useEffect(() => dialog.current?.showModal(), []);

  const playFrom = (/** @type {number} */ at) => {
    if (!audio.current) return;
    // A turn is stamped when its reply is ready; the question came before it.
    audio.current.currentTime = Math.max(0, at);
    void audio.current.play().catch(() => {});
  };
  const s = call.summary || {};

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={(e) => e.target === dialog.current && onClose()}
      aria-label="Conversation"
      className="on-paper me-0 ms-auto my-0 h-dvh max-h-none w-[min(42rem,100vw)] max-w-none overflow-y-auto bg-white p-0 text-ink backdrop:bg-ink/60"
    >
      <div className="space-y-6 p-6 sm:p-8">
        <div className="flex items-start gap-4">
          <div className="flex-1">
            <h2 className="text-[21px] font-medium leading-snug">{s.headline || "Conversation without a summary"}</h2>
            <p className="mt-1 text-[15px] text-slate">
              {when(call.started_at)}, {duration(call.duration_s)} long, in {/** @type {any} */ (LABELS.language)[call.language] || "Arabic"} with {call.agent}
            </p>
          </div>
          <button type="button" onClick={onClose} className="min-h-11 rounded-control border border-[#9fb6c1] px-4 text-[15px] hover:bg-paper">
            Close
          </button>
        </div>

        <dl className="grid grid-cols-[9rem_1fr] gap-x-4 gap-y-2 text-[15px]">
          <dt className="text-slate">Outcome</dt>
          <dd><Outcome call={call} /></dd>
          {s.next_step && <><dt className="text-slate">Next step</dt><dd>{s.next_step}</dd></>}
          {s.unanswered?.length > 0 && (
            <><dt className="text-slate">Not answered</dt><dd>{s.unanswered.map((/** @type {string} */ q) => <p key={q}>{q}</p>)}</dd></>
          )}
          {call.cards?.length > 0 && <><dt className="text-slate">Pages shown</dt><dd>{call.cards.join(", ")}</dd></>}
        </dl>

        {noAudio ? (
          <p className="text-[15px] text-slate">The recording is no longer on the server.</p>
        ) : (
          <audio ref={audio} controls preload="metadata" className="w-full" src={`/api/dashboard/calls/${call.id}/audio`} onError={() => setNoAudio(true)} />
        )}

        <ol className="space-y-5">
          {call.turns.map((/** @type {any} */ turn, /** @type {number} */ i) => (
            <li key={i} className="space-y-2">
              {turn.question && (
                <p dir="auto" className="ms-auto w-fit max-w-[85%] rounded-control bg-[#ece0c4] px-4 py-2">{turn.question}</p>
              )}
              {turn.answer && (
                <div className="flex gap-3">
                  <Chevron className="mt-[0.55em] h-3.5 w-5 shrink-0 text-teal-deep" />
                  <div className="flex-1">
                    <p dir="auto">{turn.answer}</p>
                    {!noAudio && (
                      <button
                        type="button"
                        onClick={() => playFrom(i ? call.turns[i - 1].at : 0)}
                        className="text-[14px] text-teal-deep underline underline-offset-2"
                      >
                        Play from {duration(i ? call.turns[i - 1].at : 0)}
                      </button>
                    )}
                  </div>
                </div>
              )}
            </li>
          ))}
        </ol>
      </div>
    </dialog>
  );
}

export default function Dashboard() {
  const [calls, setCalls] = useState(/** @type {any[] | null} */ (null));
  const [failed, setFailed] = useState(false);
  const [filters, setFilters] = useState(NO_FILTERS);
  const [open, setOpen] = useState(/** @type {any} */ (null));

  const load = () =>
    fetch("/api/dashboard/calls")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((data) => {
        setCalls(data.calls);
        setFailed(false);
      })
      .catch(() => setFailed(true));
  useEffect(() => void load(), []);

  const shown = useMemo(() => filterCalls(calls || [], filters), [calls, filters]);
  const stats = useMemo(() => aggregate(shown), [shown]);
  const set = (/** @type {Partial<typeof NO_FILTERS>} */ patch) => setFilters((f) => ({ ...f, ...patch }));
  const options = (/** @type {Record<string, string>} */ labels) =>
    Object.entries(labels).map(([value, label]) => <option key={value} value={value}>{label}</option>);

  return (
    <div className="on-paper min-h-full bg-paper text-ink">
      <header className="bg-ink text-paper">
        <div className="mx-auto flex max-w-6xl items-center gap-6 px-5 py-4 sm:px-8">
          <img src="/brand/alat-logo.svg" alt="Alat" className="h-5" />
          <h1 className="text-[17px] font-medium">Assistant dashboard</h1>
          <a href="/" className="ms-auto text-[15px] text-teal hover:underline">Talk to the assistant</a>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-10 px-5 py-8 sm:px-8">
        {failed && <p role="alert" className="text-bad">The conversations could not be loaded. Reload the page to try again.</p>}
        {calls?.length === 0 && (
          <p className="max-w-xl text-[19px]">
            No conversations yet. They appear here once a visitor has asked something and the call has ended.
          </p>
        )}

        {calls && calls.length > 0 && (
          <>
            <div className="flex flex-wrap gap-3">
              <select aria-label="Period" className="field w-auto" value={filters.days} onChange={(e) => set({ days: e.target.value })}>
                <option value="">All time</option>
                <option value="1">Last 24 hours</option>
                <option value="7">Last 7 days</option>
                <option value="30">Last 30 days</option>
              </select>
              <select aria-label="Visitor" className="field w-auto" value={filters.visitor} onChange={(e) => set({ visitor: e.target.value })}>
                <option value="">All visitors</option>
                {options(LABELS.visitor_type)}
              </select>
              <select aria-label="Outcome" className="field w-auto" value={filters.outcome} onChange={(e) => set({ outcome: e.target.value })}>
                <option value="">All outcomes</option>
                {options(LABELS.outcome)}
              </select>
              <input
                type="search"
                aria-label="Search the conversations"
                placeholder="Search the conversations"
                dir="auto"
                className="field w-64 flex-1 placeholder:text-slate"
                value={filters.search}
                onChange={(e) => set({ search: e.target.value })}
              />
            </div>

            <dl className="grid grid-cols-2 gap-6 border-b border-rule pb-8 lg:grid-cols-4">
              <Figure value={String(stats.total)} label={stats.total === 1 ? "conversation" : "conversations"} />
              <Figure value={stats.answeredShare === null ? "None yet" : `${Math.round(stats.answeredShare * 100)}%`} label="fully answered, of those about Alat" />
              <Figure value={duration(stats.averageLength)} label="average length, in minutes" />
              <Figure value={String(stats.pagesOpened)} label="ended up with a page of alat.com on screen" />
            </dl>

            <section>
              <h2 className="text-[19px] font-medium">Questions the assistant couldn't answer</h2>
              {stats.unanswered.length === 0 ? (
                <p className="mt-2 text-slate">None in this selection.</p>
              ) : (
                <>
                  <p className="mt-1 max-w-2xl text-slate">
                    Add an answer to data/alat_knowledge.md and the assistant will give it from the next restart.
                  </p>
                  <ul className="mt-3 max-h-80 overflow-y-auto">
                    {stats.unanswered.map(({ question, count, call }) => (
                      <li key={question} className="border-b border-rule">
                        <button type="button" onClick={() => setOpen(call)} className="flex w-full gap-4 py-2.5 text-start hover:text-teal-deep">
                          <span className="flex-1">{question}</span>
                          <span className="whitespace-nowrap text-[15px] text-slate">
                            {count > 1 ? `asked ${count} times, last on ` : ""}{when(call.started_at)}
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </section>

            <div className="grid gap-10 lg:grid-cols-2">
              <Bars title="What they asked about" rows={stats.topics} />
              <Bars title="Who they were" rows={stats.visitors} />
            </div>

            <section>
              <div className="flex items-baseline justify-between">
                <h2 className="text-[19px] font-medium">Conversations</h2>
                <button type="button" onClick={() => void load()} className="min-h-11 text-[15px] text-teal-deep hover:underline">Refresh</button>
              </div>
              <div className="mt-2 overflow-x-auto">
                <table className="w-full min-w-[44rem] text-start text-[15px]">
                  <thead className="text-slate">
                    <tr className="border-b border-rule [&>th]:py-2 [&>th]:pe-4 [&>th]:text-start [&>th]:font-normal">
                      <th>When</th><th>What they wanted</th><th>Visitor</th><th>Outcome</th><th>Length</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shown.map((call) => (
                      <tr key={call.id} onClick={() => setOpen(call)} className="cursor-pointer border-b border-rule align-top hover:bg-white [&>td]:py-3 [&>td]:pe-4">
                        <td className="whitespace-nowrap">{when(call.started_at)}</td>
                        <td>
                          <button type="button" dir="auto" className="text-start">
                            {call.summary?.headline || call.turns.find((/** @type {any} */ t) => t.question)?.question}
                          </button>
                        </td>
                        <td className="whitespace-nowrap">{/** @type {any} */ (LABELS.visitor_type)[call.summary?.visitor_type] || ""}</td>
                        <td><Outcome call={call} /></td>
                        <td className="tabular-nums">{duration(call.duration_s)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {shown.length === 0 && <p className="py-4 text-slate">No conversations match. Clear a filter to see more.</p>}
              </div>
            </section>
          </>
        )}
      </main>

      {open && <Detail call={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
