import assert from "node:assert/strict";
import { test } from "node:test";

import { aggregate, duration, filterCalls } from "./derive.js";

const call = (id, at, summary, extra = {}) => ({
  id, started_at: at, duration_s: 60, cards: [], turns: [{ question: "q", answer: "Lenovo" }], summary, ...extra,
});
const CALLS = [
  call("a", "2026-12-29T08:00:00Z", { outcome: "answered", visitor_type: "job_seeker", topics: ["careers"], unanswered: [] }, { cards: ["careers"] }),
  call("b", "2026-12-20T08:00:00Z", { outcome: "not_answered", visitor_type: "partner", topics: ["careers", "contact"], unanswered: ["What is the phone number?"] }),
  call("c", "2026-10-01T08:00:00Z", { outcome: "off_topic", visitor_type: "general", topics: ["other"], unanswered: [] }),
  call("d", "2026-12-29T09:00:00Z", {}),
];
const NOW = Date.parse("2026-12-29T12:00:00Z");
const ALL = { days: "", visitor: "", outcome: "", search: "" };

test("off-topic and unsummarised conversations do not count against the answered share", () => {
  const stats = aggregate(CALLS);
  assert.equal(stats.total, 4);
  assert.equal(stats.answeredShare, 0.5);
  assert.equal(stats.pagesOpened, 1);
  assert.deepEqual(stats.topics[0], { key: "careers", label: "Careers", count: 2 });
  assert.equal(stats.unanswered[0].call.id, "b");
});

test("filters combine, and an unsummarised call can be found", () => {
  const ids = (f) => filterCalls(CALLS, { ...ALL, ...f }, NOW).map((c) => c.id);
  assert.deepEqual(ids({ days: "7" }), ["a", "d"]);
  assert.deepEqual(ids({ days: "30", outcome: "not_answered" }), ["b"]);
  assert.deepEqual(ids({ outcome: "unknown" }), ["d"]);
  assert.equal(ids({ search: "lenovo" }).length, 4);
});

test("a question several visitors asked is listed once, most asked first", () => {
  const asked = (id, ...unanswered) => call(id, "2026-12-29T08:00:00Z", { outcome: "partly_answered", unanswered });
  const { unanswered } = aggregate([asked("new", "Any salaries?", "What is the price?"), asked("old", "What is the price")]);
  assert.deepEqual(unanswered.map((u) => [u.question, u.count, u.call.id]), [["What is the price?", 2, "new"], ["Any salaries?", 1, "new"]]);
});

test("nothing recorded yet", () => {
  assert.equal(aggregate([]).answeredShare, null);
  assert.equal(duration(125.4), "2:05");
});
