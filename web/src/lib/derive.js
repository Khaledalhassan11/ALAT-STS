// @ts-check
/** What the dashboard shows, worked out from the recorded conversations.
 *  The keys are the ones alat/recording.py writes. */

export const LABELS = {
  visitor_type: {
    partner: "Possible partner",
    investor: "Investor",
    supplier: "Supplier",
    job_seeker: "Job seeker",
    media: "Media",
    student: "Student",
    general: "Not clear",
  },
  topics: {
    company: "The company",
    sectors: "Sectors and products",
    partnerships: "Partnerships",
    careers: "Careers",
    suppliers: "Becoming a supplier",
    leadership: "Leadership",
    news: "News",
    sustainability: "Sustainability",
    contact: "Contact details",
    privacy: "Privacy",
    misconduct: "Reporting misconduct",
    other: "Something else",
  },
  outcome: {
    answered: "Answered",
    partly_answered: "Partly answered",
    not_answered: "Not answered",
    off_topic: "Not about Alat",
    no_conversation: "No conversation",
    unknown: "Not summarised",
  },
  language: { ar: "Arabic", en: "English" },
};

/** @param {any} call */
export const outcomeOf = (call) => call.summary?.outcome || "unknown";

/** @param {number} seconds */
export function duration(seconds) {
  const s = Math.round(seconds || 0);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** @param {any[]} calls @param {{ days: string, visitor: string, outcome: string, search: string }} f @param {number} [now] */
export function filterCalls(calls, f, now = Date.now()) {
  const needle = f.search.trim().toLowerCase();
  return calls.filter((call) => {
    if (f.days && now - Date.parse(call.started_at) > Number(f.days) * 86_400_000) return false;
    if (f.visitor && call.summary?.visitor_type !== f.visitor) return false;
    if (f.outcome && outcomeOf(call) !== f.outcome) return false;
    if (!needle) return true;
    const text = [call.summary?.headline, ...call.turns.flatMap((/** @type {any} */ t) => [t.question, t.answer])];
    return text.join(" ").toLowerCase().includes(needle);
  });
}

/** Most frequent first. @param {string[]} keys @param {Record<string, string>} labels */
function ranked(keys, labels) {
  /** @type {Map<string, number>} */
  const counts = new Map();
  for (const key of keys) counts.set(key, (counts.get(key) || 0) + 1);
  return [...counts]
    .map(([key, count]) => ({ key, label: labels[key] || key, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

/** The same question from several visitors is one gap, asked several times.
 *  Most asked first; `call` is the latest that asked it. Calls come newest first.
 *  @param {any[]} calls */
function openQuestions(calls) {
  /** @type {Map<string, { question: string, count: number, call: any }>} */
  const found = new Map();
  for (const call of calls) {
    for (const question of call.summary?.unanswered || []) {
      const key = question.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
      const seen = found.get(key);
      if (seen) seen.count += 1;
      else found.set(key, { question, count: 1, call });
    }
  }
  return [...found.values()].sort((a, b) => b.count - a.count);
}

/** @param {any[]} calls */
export function aggregate(calls) {
  // "Answered" is a share of the conversations that asked something about Alat.
  const judged = calls.filter((c) => ["answered", "partly_answered", "not_answered"].includes(outcomeOf(c)));
  return {
    total: calls.length,
    answeredShare: judged.length ? judged.filter((c) => outcomeOf(c) === "answered").length / judged.length : null,
    averageLength: calls.length ? calls.reduce((sum, c) => sum + c.duration_s, 0) / calls.length : 0,
    pagesOpened: calls.filter((c) => c.cards?.length).length,
    topics: ranked(calls.flatMap((c) => c.summary?.topics || []), LABELS.topics),
    visitors: ranked(calls.map((c) => c.summary?.visitor_type).filter(Boolean), LABELS.visitor_type),
    unanswered: openQuestions(calls),
  };
}
