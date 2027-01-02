import assert from "node:assert/strict";
import { test } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { Conversations } from "../../src/ui/conversations.ts";
import { FakeHost } from "../../src/ui/fake-host.ts";
import { env } from "../../src/ui/dom.ts";
import { answerText } from "../../src/ui/transcript.ts";
import type { Chat } from "../../src/ui/chat.ts";

env.win = globalThis as typeof env.win;

function setup() {
  const host = new FakeHost({ speed: 0, noHistory: true });
  const announcements: string[] = [];
  const chats = new Conversations({
    host, onChange() {}, blockReason: () => null, turnEnded: (stop) => announcements.push(stop),
    sessionChanged() {}, shownChanged() {}, setupFailed() {}, expand: async (text) => text,
  });
  return { host, chats, announcements };
}

const answer = (chat: Chat) => chat.tr.messages.map((m) => m.role === "assistant" ? answerText(m) : "").join("");
const until = async (condition: () => boolean) => {
  const deadline = Date.now() + 5000;
  while (!condition()) { assert.ok(Date.now() < deadline, "timed out waiting for the fake session"); await delay(5); }
};

test("local attachments go to the agent, but only their names enter history and a retry never drops them silently", async () => {
  const { chats, host } = setup();
  const chat = chats.current;
  const base = { ref: { libraryID: 0 }, pinned: false, auto: false };
  host.sim.nextAnswer = "OK";
  await chat.send("Summarize", [
    { ...base, kind: "file", id: "f", label: "facts.txt", text: "secret text" },
    { ...base, kind: "image", id: "i", label: "plot.png", image: { mime: "image/png", data: "encoded" } },
  ]);
  assert.match(host.sim.prompts[0]!.text, /secret text/);
  assert.equal(host.sim.prompts[0]!.images?.[0]?.data, "encoded");
  const assistant = chat.tr.messages.find(m => m.role === "assistant")!;
  chat.retry(assistant.id);
  assert.equal(chat.busy, false);
  const id = chat.saved!.id;
  await chats.dispose();
  const events = JSON.stringify(await host.loadEvents(id));
  assert.match(events, /facts\.txt/);
  assert.match(events, /plot\.png/);
  assert.doesNotMatch(events, /secret text|encoded/);
});

test("an unsupported picture blocks the request instead of sending the text alone", async () => {
  const { chats, host } = setup();
  const chat = chats.current;
  Object.assign(await chat.ensureSession(), { supportsImages: false });
  await chat.send("Read this", [{ ref: { libraryID: 0 }, pinned: false, auto: false, kind: "image",
    id: "i", label: "plot.png", image: { mime: "image/png", data: "encoded" } }]);
  assert.equal(host.sim.prompts.length, 0);
  assert.equal(chat.busy, false);
  await chats.dispose();
});

test("new chat during startup preserves the submitted agent, saves its complete answer and releases the process", async () => {
  const { host, chats, announcements } = setup();
  const a = chats.current;
  const initial = host.getSettings().backend;
  host.sim.nextAnswer = "still running in the background";
  const pending = a.send("first question", []);
  const staleRow = a.saved!;
  assert.equal(staleRow.agentSessionId, "");
  chats.newChat();
  await host.setSettings({ backend: initial === "codex" ? "claude-code" : "codex" });
  await pending;
  assert.equal(chats.current.tr.messages.length, 0);
  assert.equal(chats.find(staleRow.id), undefined);
  assert.equal(host.sim.closed, 1);
  assert.deepEqual(announcements, [], "background completions are not the foreground answer");
  assert.equal(await chats.open(staleRow), true);
  assert.equal(chats.current.backend, initial);
  assert.ok(chats.current.saved!.agentSessionId, "the stale row cannot discard the agent session id");
  assert.equal(answer(chats.current), "still running in the background");
  assert.equal(chats.current.busy, false);
  assert.deepEqual((await host.loadEvents(staleRow.id)).filter((e) => e.t === "turn_end").map((e) => e.stop), ["end_turn"]);
  await chats.dispose();
});

test("switching to a saved chat and back while streaming reattaches without starting a second prompt", async () => {
  const { host, chats } = setup();
  host.sim.nextAnswer = "answer B";
  await chats.current.send("question B", []);
  const b = chats.current.saved!;
  chats.newChat();
  const a = chats.current;
  await a.ensureSession();
  const session = a.session;
  host.sim.speed = 3;
  const long = "only in the first chat ".repeat(400).trimEnd();
  host.sim.nextAnswer = long;
  const sending = a.send("question A", []);
  await until(() => answer(a).length > 0);
  const before = answer(a).length;
  host.sim.speed = 1;
  assert.ok(await chats.open(b));
  assert.equal(answer(chats.current), "answer B");
  assert.ok(answer(a).length > before, "deltas kept flowing while history opened");
  const hiddenLength = answer(a).length;
  await until(() => answer(a).length > hiddenLength);
  assert.ok(await chats.open(a.saved!));
  assert.equal(chats.current, a);
  assert.equal(a.session, session);
  assert.equal(a.activity, "running");
  host.sim.speed = 0;
  await sending;
  assert.equal(answer(a), long);
  assert.equal(host.sim.prompts.length, 2);
  assert.ok(await chats.open(b));
  assert.equal(answer(chats.current), "answer B", "no cross-chat text");
  await chats.dispose();
});

test("two running conversations keep permission cards, cancellation, titles and events isolated", async () => {
  const { host, chats } = setup();
  const a = chats.current;
  const first = a.send("request permission A", []);
  chats.newChat();
  const b = chats.current;
  const second = b.send("request permission B", []);
  await until(() => a.activity === "waiting" && b.activity === "waiting");
  await chats.find(a.saved!.id)!.rename("background name");
  assert.ok(await chats.open(a.saved!));
  assert.ok(await chats.open(a.saved!), "clicking the active row does not restart it");
  const turn = a.tr.running!;
  chats.current.answerPermission(turn, "perm-1", "deny");
  await first;
  assert.match(answer(a), /won't add the note/);
  assert.equal(b.activity, "waiting", "identical permission ids are per session");
  assert.ok(await chats.open(b.saved!));
  await chats.current.stop();
  await second;
  const stops = async (chat: Chat) => (await host.loadEvents(chat.saved!.id)).filter((e) => e.t === "turn_end").map((e) => e.stop);
  assert.deepEqual(await stops(a), ["end_turn"]);
  assert.deepEqual(await stops(b), ["cancelled"]);
  assert.equal((await host.sessions()).find((s) => s.id === a.saved!.id)?.title, "background name");
  await chats.dispose();
});

test("a delayed history read cannot override a newer chat", async () => {
  const { host, chats } = setup();
  host.sim.nextAnswer = "the stale chat";
  await chats.current.send("saved", []);
  const old = chats.current.saved!;
  chats.newChat();
  const read = host.loadEvents.bind(host);
  let release!: () => void;
  host.loadEvents = async (id) => { await new Promise<void>((r) => { release = r; }); return read(id); };
  const opening = chats.open(old);
  await until(() => !!release);
  chats.newChat();
  const latest = chats.current;
  release();
  assert.equal(await opening, false);
  assert.equal(chats.current, latest);
  assert.equal(chats.current.tr.messages.length, 0);
  await chats.dispose();
});

test("clearing history while another chat is still running leaves no late events or processes", async () => {
  const { host, chats } = setup();
  const a = chats.current;
  await a.ensureSession();
  host.sim.nextAnswer = "late answer";
  const sending = a.send("a question", []);
  chats.newChat();
  chats.clear();
  await host.clearHistory();
  await sending;
  assert.deepEqual(await host.sessions(), []);
  assert.equal(host.sim.closed, 1);
  await chats.dispose();
});
