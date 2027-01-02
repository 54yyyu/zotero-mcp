import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { setImmediate as nextTick } from "node:timers/promises";
import type { ContextChip, StartOpts } from "../../src/types.ts";
import type { Chat } from "../../src/ui/chat.ts";
import { Conversations } from "../../src/ui/conversations.ts";
import { env } from "../../src/ui/dom.ts";
import { FakeHost } from "../../src/ui/fake-host.ts";
import { replay } from "../../src/ui/transcript.ts";
import { historyForPrompt } from "../../src/ui/turn-history.ts";
import { ChipState } from "../../src/ui/context.ts";

env.win = globalThis as typeof env.win;

function setup(t: TestContext) {
  const host = new FakeHost({ speed: 0, noHistory: true });
  const starts: StartOpts[] = [];
  const start = host.runtime.start.bind(host.runtime);
  host.runtime.start = async opts => { starts.push(opts); return start(opts); };
  const chats = new Conversations({
    host, onChange() {}, blockReason: () => null, turnEnded() {}, sessionChanged() {},
    shownChanged() {}, setupFailed() {}, expand: async text => text,
  });
  t.after(() => chats.dispose());
  const ask = (question: string, answer: string, chips: ContextChip[] = []) => {
    host.sim.nextAnswer = answer;
    return chats.current.send(question, chips);
  };
  return { host, chats, chat: chats.current, starts, ask };
}

const userIds = (chat: Chat) => chat.tr.messages.filter(m => m.role === "user").map(m => m.id);

test("restoring a question does not pull in a different focused paper, even after removing a restored chip", () => {
  const paper: ContextChip = { kind: "reader", id: "other", label: "Other paper", auto: true, pinned: false, ref: { libraryID: 1 } };
  const state = new ChipState({ currentContext: () => [paper] });
  state.restore([{ kind: "item", id: "original", label: "Original", ref: { libraryID: 1 } }]);
  assert.deepEqual(state.current().map((c) => c.id), ["original"]);
  state.remove(state.current()[0]!);
  assert.deepEqual(state.current(), []);
  state.restore([]);
  assert.deepEqual(state.current(), []);
});

test("rewind cuts at the selected id, keeps the same chat and a locked title, and sends nothing", async t => {
  const { host, chat, ask } = setup(t);
  await ask("same question", "answer to keep");
  const retained = chat.tr;
  await ask("same question", "answer to remove");
  await ask("later question", "later answer");
  await chat.rename("My own title");
  const old = chat.saved!;
  const [, target] = userIds(chat);
  assert.equal(await chat.rewind(target!), true);
  assert.deepEqual(chat.tr, retained);
  assert.equal(chat.session, null);
  assert.equal(host.sim.closed, 1);
  assert.equal(host.sim.prompts.length, 3);
  const sessions = await host.sessions();
  assert.equal(sessions.length, 1);
  for (const row of [chat.saved!, sessions[0]!]) {
    assert.equal(row.id, old.id);
    assert.equal(row.backend, old.backend);
    assert.equal(row.cwd, old.cwd);
    assert.equal(row.agentSessionId, "");
    assert.equal(row.title, "My own title");
    assert.equal(row.titleLocked, true);
  }
  assert.deepEqual(replay(await host.loadEvents(old.id)), retained);
});

test("a stale history row reopens on the original backend with a fresh session and the retained prefix just once", async t => {
  const { host, chats, chat, starts, ask } = setup(t);
  await host.setSettings({ backend: "codex", chatFolder: "/old-folder" });
  await ask("keep this question", "keep this answer");
  const prefix = historyForPrompt(chat.tr.messages);
  assert.ok(prefix);
  const chip: ContextChip = {
    id: "img", kind: "image", label: "deleted.png", auto: false, pinned: false,
    ref: { libraryID: 1 }, image: { mime: "image/png", data: "AQ==" },
  };
  await ask("discard me", "discard my answer", [chip]);
  const stale = chat.saved!;
  assert.ok(stale.agentSessionId);
  assert.ok(await chat.rewind(userIds(chat)[1]!));
  assert.equal(chat.isShown(chip), false);
  assert.deepEqual(chat.lastContext, []);
  chats.newChat();
  await host.setSettings({ backend: "pi", chatFolder: "/new-folder" });
  assert.ok(await chats.open(stale));
  await chats.current.ensureSession(); // a picker or composer focus warms the session
  assert.equal(host.sim.prompts.length, 2);
  assert.equal(starts.length, 2);
  assert.equal(starts[1]!.backend, stale.backend);
  assert.equal(starts[1]!.cwd, stale.cwd);
  assert.equal(starts[1]!.resumeSessionId, undefined);
  await ask("replacement", "new answer");
  const prompt = host.sim.prompts[2]!;
  assert.ok(prompt.text.includes(prefix));
  assert.ok(prompt.text.endsWith("replacement"));
  assert.doesNotMatch(prompt.text, /discard|deleted\.png/);
  assert.equal(prompt.images?.length ?? 0, 0);
  const fresh = chats.current.saved!;
  assert.ok(fresh.agentSessionId && fresh.agentSessionId !== stale.agentSessionId);
  assert.equal(fresh.id, stale.id);
  await ask("follow up", "ok");
  assert.equal(host.sim.prompts[3]!.text, "follow up");
  chats.newChat();
  assert.ok(await chats.open(stale));
  await ask("after reopening", "ok");
  assert.equal(starts.at(-1)!.resumeSessionId, fresh.agentSessionId);
  assert.equal(host.sim.prompts[4]!.text, "after reopening");
});

test("rewinding the first question empties the saved conversation without reusing any old context", async t => {
  const { chat, host, starts, ask } = setup(t);
  await ask("old question", "old answer");
  await chat.rename("Keep my title");
  const id = chat.saved!.id;
  assert.ok(await chat.rewind(userIds(chat)[0]!));
  assert.equal(chat.saved!.id, id);
  assert.equal(chat.tr.messages.length, 0);
  assert.deepEqual(await host.loadEvents(id), []);
  assert.equal(host.sim.prompts.length, 1);
  await ask("start afresh", "ok");
  assert.equal(starts[1]!.resumeSessionId, undefined);
  assert.equal(host.sim.prompts[1]!.text, "start afresh");
  assert.equal(userIds(chat).length, 1);
  assert.equal(chat.saved!.id, id);
  assert.equal(chat.saved!.title, "Keep my title");
  assert.equal(chat.saved!.titleLocked, true);
});

test("a failed bridge start does not consume the prefix or add the unsent question to it", async t => {
  const { host, chats, chat, starts, ask } = setup(t);
  await ask("keep", "one");
  const prefix = historyForPrompt(chat.tr.messages);
  await ask("discard", "two");
  assert.ok(await chat.rewind(userIds(chat)[1]!));
  host.sim.startFails = "start";
  await ask("never delivered", "unused");
  assert.equal(host.sim.prompts.length, 2);
  assert.equal(chat.saved!.agentSessionId, "");
  const [saved] = await host.sessions();
  chats.newChat();
  assert.ok(await chats.open(saved!));
  await ask("try again", "ok");
  assert.equal(starts.at(-1)!.resumeSessionId, undefined);
  const prompt = host.sim.prompts[2]!.text;
  assert.ok(prompt.includes(prefix));
  assert.doesNotMatch(prompt, /discard|never delivered/);
  assert.ok(prompt.endsWith("try again"));
});

test("unknown, non-user and busy targets never rewind or interrupt a running prompt", async t => {
  const { chat, host, ask } = setup(t);
  assert.equal(await chat.rewind("missing"), false);
  await ask("first", "answer");
  assert.equal(await chat.rewind("missing"), false);
  assert.equal(await chat.rewind(chat.tr.messages[1]!.id), false);
  const pending = ask("second", "second answer");
  assert.equal(chat.busy, true);
  assert.equal(await chat.rewind(userIds(chat)[0]!), false);
  await pending;
  assert.equal(host.sim.closed, 0);
  assert.equal(userIds(chat).length, 2);
  assert.deepEqual(replay(await host.loadEvents(chat.saved!.id)), chat.tr);
});

test("a failed disk rewrite leaves both the displayed conversation and saved events intact", async t => {
  const { host, chat, starts, ask } = setup(t);
  await ask("keep", "one");
  await ask("also keep", "two");
  const before = structuredClone({ tr: chat.tr, saved: chat.saved! });
  const events = await host.loadEvents(before.saved.id);
  let attempted = false;
  host.rewindSession = async () => { attempted = true; throw new Error("disk full"); };
  assert.equal(await chat.rewind(userIds(chat)[1]!).catch(() => false), false);
  assert.ok(attempted);
  assert.deepEqual(chat.tr, before.tr);
  assert.deepEqual(chat.saved, before.saved);
  assert.equal(chat.busy, false);
  assert.deepEqual(await host.loadEvents(before.saved.id), events);
  await ask("continue", "ok");
  assert.equal(starts.at(-1)!.resumeSessionId, before.saved.agentSessionId);
  assert.equal(host.sim.prompts[2]!.text, "continue");
});

test("the last pending event is written before the history cut, never appended behind it", async t => {
  const { host, chat, ask } = setup(t);
  await ask("keep", "one");
  const before = chat.tr;
  const append = host.appendEvent.bind(host);
  const rewind = host.rewindSession.bind(host);
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  let cuts = 0;
  host.appendEvent = async (s, ev) => { if (ev.t === "turn_end") await gate; await append(s, ev); };
  host.rewindSession = async (...args) => { cuts++; return rewind(...args); };
  await ask("discard", "two");
  const pending = chat.rewind(userIds(chat)[1]!);
  await nextTick();
  const busy = chat.busy;
  const earlyCuts = cuts;
  release();
  assert.equal(busy, true);
  assert.equal(earlyCuts, 0);
  assert.ok(await pending);
  assert.equal(cuts, 1);
  assert.deepEqual(replay(await host.loadEvents(chat.saved!.id)), before);
});
