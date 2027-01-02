import assert from "node:assert/strict";
import { test } from "node:test";
import type { AgentSession, ChatEvent, Spawner, StartOpts } from "../../src/types.ts";
import { polishNote, readEdit } from "../../src/zotero/note-polish.ts";
import { agyInit, agyResult, mockAgy } from "../agent/mock-agy.ts";

const choice = { backend: "claude-code", model: "sonnet", question: "What changed?" } as const;
const section = (body: string) => `## Results\n${body}\n<!--note-end-->`;

test("a complete edit can change prose but must preserve links, math, tables and drawings", () => {
  const original = [
    "Hi! [Study](zotero://open-pdf/library/items/ABCDEFGH?page=3) and [data](https://example.org/data).",
    "The formula is $x^2$.", "| Test | Result |\n| --- | --- |\n| A | 0.72 |",
    "```mermaid\ngraph LR\nA-->B\n```", "```svg\n<svg><rect/></svg>\n```",
  ].join("\n\n");
  const edited = original.replace("Hi! ", "");
  assert.deepEqual(readEdit(section(edited), original), { heading: "Results", markdown: edited });
  for (const part of ["page=3", "example.org", "x^2", "0.72", "A-->B", "rect"]) {
    assert.equal(readEdit(section(edited.replace(part, "changed")), original), null, part);
  }
  for (const malformed of ["## Results\nPartial", section(" "), section(edited) + "\n" + section(edited)]) {
    assert.equal(readEdit(malformed, original), null);
  }
});

function editor(events: ChatEvent[] = [], overrides: Partial<AgentSession> = {}) {
  const starts: StartOpts[] = [], inputs: string[] = [], replies: (string | null)[] = [];
  let listener: (event: ChatEvent) => void;
  const calls = { closed: 0, unsubscribed: 0 };
  const session = {
    currentModel: () => choice.model,
    efforts: () => [],
    on(cb) { listener = cb; return () => { calls.unsubscribed++; }; },
    respondPermission(_id, reply) { replies.push(reply); },
    async prompt(input) {
      inputs.push(input.text);
      listener({ t: "text", turn: "t", delta: section("Edited") });
      for (const event of events) listener(event);
      if (!events.some(e => e.t === "turn_end")) listener({ t: "turn_end", turn: "t", stop: "end_turn" });
    },
    async close() { calls.closed++; },
    ...overrides,
  } as AgentSession;
  const options = {
    runtime: { async start(opts: StartOpts) { starts.push(opts); return session; } },
    cwd: "/notes", spawner: {} as Spawner, auth: "subscription" as const, env: {},
  };
  return { options, starts, session, inputs, replies, calls };
}

test("one locked turn uses the chosen model and only the clicked question and answer", async () => {
  const m = editor();
  assert.deepEqual(await polishNote(m.options, choice, "Original"), { heading: "Results", markdown: "Edited" });
  assert.equal(m.starts.length, 1);
  const start = m.starts[0]!;
  assert.equal(start.backend, choice.backend);
  assert.equal(start.model, choice.model);
  assert.equal(start.auth, "subscription");
  assert.ok(start.ephemeral && start.locked && !start.resumeSessionId);
  assert.deepEqual(m.inputs.map(s => JSON.parse(s)), [{ question: choice.question, answer: "Original" }]);
  assert.deepEqual(m.calls, { closed: 1, unsubscribed: 1 });
});

test("Antigravity polishes only the clicked Q&A with the selected subscription model", async () => {
  const m = editor();
  const agy = mockAgy([agyInit, agyResult(section("Result: $x^2$."))]);
  const selected = { ...choice, backend: "antigravity", model: "gemini-3.5-flash" } as const;
  const original = "Hi! Result: $x^2$.";
  const options = { ...m.options, spawner: agy.spawner };
  assert.deepEqual(await polishNote(options, selected, original), { heading: "Results", markdown: "Result: $x^2$." });
  assert.deepEqual(agy.data(), { question: selected.question, answer: original });
  assert.equal(agy.calls.length, 1);
  const { cwd, args } = agy.calls[0]!;
  assert.equal(cwd, options.cwd);
  assert.equal(args[args.indexOf("--model") + 1], selected.model);
  assert.deepEqual(m.starts, []);
});

test("Antigravity leaves the original available on quota errors, invalid edits or API-key auth", async () => {
  const m = editor();
  const selected = { ...choice, backend: "antigravity", model: "gemini-3.5-flash" } as const;
  const original = "Result: $x^2$.";
  for (const result of [agyResult(section(original), "ERROR"), agyResult(section("Result: $x^3$.")), agyResult("## Partial")]) {
    const agy = mockAgy([agyInit, result]);
    assert.equal(await polishNote({ ...m.options, spawner: agy.spawner }, selected, original), null);
    assert.equal(agy.calls.length, 1);
  }
  const blocked = mockAgy([agyInit, agyResult(section(original))]);
  assert.equal(await polishNote({ ...m.options, spawner: blocked.spawner, auth: "api-key" }, selected, original), null);
  assert.deepEqual(blocked.calls, []);
  assert.deepEqual(m.starts, []);
});

test("quota errors, incomplete turns, tools and permissions invalidate well-formed output", async () => {
  const events: ChatEvent[] = [
    { t: "notice", level: "error", message: "Quota exceeded" },
    { t: "turn_end", turn: "t", stop: "max_tokens" },
    { t: "tool", id: "1", turn: "t", title: "Read", kind: "read", status: "running" },
    { t: "permission", id: "2", turn: "t", title: "Read", kind: "read",
      options: [{ kind: "allow_once", id: "a", name: "Allow" }, { kind: "reject_once", id: "r", name: "Reject" }] },
  ];
  for (const event of events) {
    const m = editor([event]);
    assert.equal(await polishNote(m.options, choice, "Original"), null, event.t);
    if (event.t === "permission") assert.deepEqual(m.replies, ["r"]);
    assert.deepEqual(m.calls, { closed: 1, unsubscribed: 1 });
  }
});

test("an agent without a locked mode never sees the answer", async () => {
  const m = editor();
  m.options.spawner = { ...m.options.spawner, windows: true };
  for (const backend of ["pi", "custom"] as const) {
    assert.equal(await polishNote(m.options, { ...choice, backend }, "Original"), null);
  }
  assert.deepEqual(m.starts, []);
});

test("a different model gets no prompt, and a failed or stalled prompt is closed", async () => {
  const wrong = editor([], { currentModel: () => "other" });
  assert.equal(await polishNote(wrong.options, choice, "Original"), null);
  assert.deepEqual(wrong.inputs, []);
  assert.equal(wrong.calls.closed, 1);
  for (const prompt of [async () => { throw new Error("offline"); }, () => new Promise<void>(() => {})]) {
    const m = editor([], { prompt });
    assert.equal(await polishNote({ ...m.options, timeoutMs: 10 }, choice, "Original"), null);
    assert.equal(m.calls.closed, 1);
  }
});

test("a session arriving after the deadline is closed without sending anything", async () => {
  const m = editor();
  let release!: (s: AgentSession) => void;
  m.options.runtime.start = () => new Promise<AgentSession>(resolve => { release = resolve; });
  assert.equal(await polishNote({ ...m.options, timeoutMs: 10 }, choice, "Original"), null);
  release(m.session);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(m.inputs, []);
  assert.equal(m.calls.closed, 1);
});
