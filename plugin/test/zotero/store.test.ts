// The chat store's renameSession (zotero/store.ts): a user rename rewrites the index entry and locks it,
// and a session saved before the feature keeps whatever fields it has (no lock) — chat.ts reads that as unlocked.
// store.ts only touches Gecko's IOUtils/PathUtils at call time, so node tests shim them with a Map.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import type { ChatEvent, SavedSession } from "../../src/types.ts";

const files = new Map<string, string>();
/** Index writes that did not go through a temporary file (a crash mid-write would leave half a list). */
const direct: string[] = [];
let indexWrites = 0;
const replacements: string[] = [];
let failReplace: string | undefined;
(globalThis as Record<string, unknown>).PathUtils = { join: (...p: string[]) => p.join("/") };
(globalThis as Record<string, unknown>).IOUtils = {
  async readUTF8(path: string) { const t = files.get(path); if (t === undefined) throw new Error("no such file"); return t; },
  async writeUTF8(path: string, text: string, o: { mode?: string; tmpPath?: string } = {}) {
    if (o.tmpPath) {
      assert.equal(o.tmpPath, path + ".tmp");
      replacements.push(path);
      if (failReplace === path) { failReplace = undefined; throw new Error("disk full"); }
    }
    if (path.endsWith("index.json")) { indexWrites++; if (!o.tmpPath) direct.push(path); }
    files.set(path, o.mode === "appendOrCreate" ? (files.get(path) ?? "") + text : text);
  },
  async makeDirectory() {},
  async move(from: string, to: string) { files.set(to, files.get(from)!); files.delete(from); },
  async remove(path: string, o: { recursive?: boolean } = {}) {
    for (const k of [...files.keys()]) if (k === path || (o.recursive && k.startsWith(path + "/"))) files.delete(k);
  },
};

const { createStore } = await import("../../src/zotero/store.ts");

const session = (id: string, title: string): SavedSession => ({ id, title, backend: "claude-code", cwd: "/w", agentSessionId: `agent-${id}`, updatedAt: 1 });
const firstMessage: ChatEvent = { t: "user", id: "u1", text: "the first question", chips: [] };

describe("rewinding an existing chat", () => {
  const before: ChatEvent[] = [
    firstMessage,
    { t: "turn_start", turn: "t1" },
    { t: "text", turn: "t1", delta: "the original answer\nwith a second line" },
    { t: "turn_end", turn: "t1", stop: "end_turn" },
  ];
  const question: ChatEvent = { t: "user", id: "u2", text: "the second question", chips: [] };
  const events: ChatEvent[] = [...before, question, { t: "turn_start", turn: "t2" }, { t: "turn_end", turn: "t2", stop: "end_turn" },
    { t: "user", id: "u3", text: "another question", chips: [] }];
  const users = ["u1", "u2", "u3"];
  const old = session("a", "original");
  const next = { ...old, title: "edited", revision: 1, agentSessionId: "", historyBefore: "", updatedAt: 10 };
  async function setup(dir: string) {
    const store = createStore(dir);
    for (const ev of events) await store.appendEvent(old, ev);
    return { store, index: dir + "/index.json", log: dir + "/a.jsonl" };
  }

  it("retains only events before the selected question, keeps the same id and accepts the next send", async () => {
    const { store, index, log } = await setup("/chats/middle");
    await store.appendEvent(session("other", "untouched"), firstMessage);
    const start = replacements.length;
    assert.deepEqual(await store.rewindSession(next, "u2", users), before);
    assert.deepEqual(replacements.slice(start), [index, log], "disconnect before replacing the log");
    assert.deepEqual(await store.loadEvents("a"), before);
    assert.deepEqual((await store.sessions()).find((s) => s.id === "a"), next);
    assert.deepEqual(await store.loadEvents("other"), [firstMessage]);
    await store.appendEvent(next, question);
    assert.deepEqual(await store.loadEvents("a"), [...before, question]);
  });

  it("rewinding the first question creates an empty log and preserves the session", async () => {
    const { store, log } = await setup("/chats/first");
    assert.deepEqual(await store.rewindSession(next, "u1", users), []);
    assert.equal(files.get(log), "");
    assert.deepEqual(await store.sessions(), [next]);
    await store.appendEvent(next, firstMessage);
    assert.deepEqual(await store.loadEvents("a"), [firstMessage]);
  });

  it("rejects a stale snapshot, missing target or stale revision before writing", async () => {
    const { store } = await setup("/chats/order");
    const start = replacements.length;
    for (const ids of [["u2", "u1", "u3"], ["u1", "u2"], [...users, "u4"]]) {
      await assert.rejects(store.rewindSession(next, "u2", ids));
    }
    await assert.rejects(store.rewindSession(next, "gone", users));
    await assert.rejects(store.rewindSession({ ...next, revision: 2 }, "u2", users));
    await assert.rejects(store.rewindSession({ ...next, agentSessionId: old.agentSessionId }, "u2", users));
    assert.equal(replacements.length, start);
    assert.deepEqual(await store.loadEvents("a"), events);
  });

  it("leaves a missing, empty or malformed log or index untouched", async () => {
    const { store, index, log } = await setup("/chats/damaged");
    const start = replacements.length;
    for (const path of [log, index]) {
      const saved = files.get(path)!;
      const invalid: string[] = path === index
        ? ['{"sessions":[]}', JSON.stringify({ sessions: [old, old] })]
        : [saved + "{}\n", saved + '{"t":"unknown"}\n', saved + JSON.stringify(firstMessage)];
      for (const broken of [undefined, "", saved + "{", ...invalid]) {
        if (broken === undefined) files.delete(path); else files.set(path, broken);
        await assert.rejects(store.rewindSession(next, "u2", users));
        assert.equal(files.get(path), broken);
      }
      files.set(path, saved);
    }
    assert.equal(replacements.length, start);
  });

  it("restores the unmodified index and log when either replacement fails", async () => {
    const { store, index, log } = await setup("/chats/rollback");
    const entry = files.get(index)!;
    const original = files.get(log)!;
    for (const path of [index, log]) {
      failReplace = path;
      await assert.rejects(store.rewindSession(next, "u1", users), /disk full/);
      assert.equal(files.get(index), entry);
      assert.equal(files.get(log), original);
    }
    await store.appendEvent(old, { t: "turn_start", turn: "t3" });
    assert.deepEqual(await store.rewindSession(next, "u2", users), before, "the queue recovers");
  });

  it("serializes two windows and refuses later writes from an old session", async () => {
    const dir = "/chats/windows";
    const { store } = await setup(dir);
    const second = createStore(dir);
    const late: ChatEvent = { t: "user", id: "u4", text: "newer", chips: [] };
    const pending = second.appendEvent(old, late);
    await assert.rejects(store.rewindSession(next, "u2", users));
    await pending;
    const rewind = store.rewindSession(next, "u2", [...users, "u4"]);
    const read = second.loadEvents("a");
    const stale = second.appendEvent(old, { t: "text", turn: "t2", delta: "late" });
    await rewind;
    assert.deepEqual(await read, before, "the other window reads after the rewind finishes");
    await assert.rejects(stale);
    await assert.rejects(second.appendEvent(old, question));
    assert.deepEqual(await second.loadEvents("a"), before);
    assert.deepEqual(await second.sessions(), [next]);
  });

  it("the fake host applies the same ordering and revision checks and returns a separate array", async () => {
    const { FakeHost } = await import("../../src/ui/fake-host.ts");
    const host = new FakeHost({ speed: 0, noHistory: true });
    await assert.rejects(host.rewindSession(next, "u1", users));
    for (const ev of events) await host.appendEvent(old, ev);
    await assert.rejects(host.rewindSession(next, "u2", ["u1", "u3", "u2"]));
    await assert.rejects(host.rewindSession(next, "gone", users));
    const retained = await host.rewindSession(next, "u2", users);
    assert.deepEqual(retained, before);
    retained.length = 0;
    await assert.rejects(host.appendEvent(old, question));
    assert.deepEqual(await host.loadEvents("a"), before);
    assert.deepEqual(await host.sessions(), [next]);
    assert.deepEqual(await host.rewindSession({ ...next, revision: 2 }, "u1", ["u1"]), []);
  });
});

describe("renameSession", () => {
  it("rewrites the title and locks it in the index", async () => {
    const store = createStore("/chats/a");
    await store.appendEvent(session("abc", "the first question"), firstMessage);
    await store.renameSession("abc", "My paper chat");
    const all = await store.sessions();
    assert.equal(all.length, 1);
    assert.equal(all[0]!.title, "My paper chat");
    assert.equal(all[0]!.titleLocked, true, "a rename is the lock: no automatic source changes the title again");
  });

  it("keeps every other field of the entry", async () => {
    const store = createStore("/chats/b");
    await store.appendEvent({ ...session("keep", "q"), titleSource: "agent" }, firstMessage);
    await store.renameSession("keep", "renamed");
    const s = (await store.sessions())[0]!;
    assert.equal(s.titleSource, "agent");
    assert.equal(s.backend, "claude-code");
    assert.equal(s.cwd, "/w");
    assert.equal(s.agentSessionId, "agent-keep");
  });

  it("leaves a session saved before the feature without the lock field", async () => {
    const store = createStore("/chats/c");
    await store.appendEvent(session("old", "an old title"), firstMessage);
    const s = (await store.sessions())[0]!;
    assert.equal("titleLocked" in s, false, "chat.ts reads a missing lock as unlocked: agent titles may still apply");
  });

  it("renaming a session that does not exist is a no-op", async () => {
    const store = createStore("/chats/d");
    await store.renameSession("nope", "x");
    assert.deepEqual(await store.sessions(), []);
  });
});

describe("the index survives", () => {
  it("is always written through a temporary file", async () => {
    const store = createStore("/chats/atomic");
    await store.appendEvent(session("a", "one"), firstMessage);
    await store.renameSession("a", "renamed");
    await store.deleteSession("a");
    assert.deepEqual(direct, []);
  });

  it("a list cut off mid-write is set aside, not replaced by the chat being saved", async () => {
    const store = createStore("/chats/cut");
    await store.appendEvent(session("a", "one"), firstMessage);
    await store.appendEvent(session("b", "two"), firstMessage);
    const whole = files.get("/chats/cut/index.json")!;
    const half = whole.slice(0, whole.length / 2);
    files.set("/chats/cut/index.json", half);
    await store.appendEvent(session("c", "three"), firstMessage);
    const aside = [...files.keys()].filter((k) => k.startsWith("/chats/cut/index.json.unreadable-"));
    assert.equal(aside.length, 1, "the damaged list is kept");
    assert.equal(files.get(aside[0]!), half);
    assert.deepEqual((await store.sessions()).map((s) => s.id), ["c"]);
  });

  it("is rewritten for a new chat, a sent message, a turn's end and a changed entry, not for every streamed event", async () => {
    const store = createStore("/chats/quiet");
    const s = session("a", "one");
    const writes = async (ev: ChatEvent, of = s) => { const n = indexWrites; await store.appendEvent(of, ev); return indexWrites - n; };
    assert.equal(await writes(firstMessage), 1);
    assert.equal(await writes({ t: "turn_start", turn: "t1" }), 0);
    assert.equal(await writes({ t: "text", turn: "t1", delta: "Hello" }), 0);
    assert.equal(await writes({ t: "text", turn: "t1", delta: " there" }, { ...s, updatedAt: 99 }), 0, "a newer time alone is not news");
    assert.equal(await writes({ t: "text", turn: "t1", delta: "." }, { ...s, title: "The agent's title" }), 1);
    assert.equal(await writes({ t: "turn_end", turn: "t1", stop: "end_turn" }, { ...s, title: "The agent's title" }), 1);
    assert.equal((await store.loadEvents("a")).length, 6, "every event is in the chat's own file");
    assert.equal((await store.sessions())[0]!.title, "The agent's title");
  });

  it("after a rename elsewhere, the next event writes this chat's entry again", async () => {
    const store = createStore("/chats/renamed");
    const s = session("a", "one");
    await store.appendEvent(s, firstMessage);
    await store.renameSession("a", "mine");
    await store.appendEvent({ ...s, title: "mine", titleLocked: true }, { t: "text", turn: "t1", delta: "x" });
    const got = (await store.sessions())[0]!;
    assert.equal(got.title, "mine");
    assert.equal(got.titleLocked, true);
  });
});

describe("clear history", () => {
  it("Zotero's separate Settings pane stops every panel and clears after pending writes", async () => {
    const { createSettingsHost } = await import("../../src/zotero/settings-host.ts");
    (globalThis as Record<string, unknown>).Zotero = { Prefs: { registerObserver() {}, unregisterObserver() {} } };
    const history = { listeners: new Set<() => void>() };
    const open = () => createSettingsHost({ version: "test", win: { matchMedia: () => ({}) }, dataDir: "/chats/shared", history });
    const pane = open(), first = open(), second = open();
    const refreshes: Promise<SavedSession[]>[] = [];
    for (const panel of [first, second]) history.listeners.add(() => refreshes.push(panel.store.sessions()));
    const a = first.store.appendEvent(session("a", "first"), firstMessage);
    const b = second.store.appendEvent(session("b", "second"), firstMessage);
    const clearing = pane.host.clearHistory();
    assert.equal(refreshes.length, 2, "both panels are notified synchronously");
    const c = first.store.appendEvent(session("c", "new chat"), firstMessage);
    await Promise.all([a, b, clearing, c]);
    assert.deepEqual(await Promise.all(refreshes), [[], []]);
    assert.deepEqual(await second.store.loadEvents("a"), []);
    assert.deepEqual(await first.store.loadEvents("b"), []);
    assert.deepEqual((await pane.store.sessions()).map((s) => s.id), ["c"]);
    for (const host of [pane, first, second]) host.dispose();
  });

  it("removes every chat; one saved afterwards starts a new list", async () => {
    const store = createStore("/chats/clear");
    await store.appendEvent(session("a", "one"), firstMessage);
    await store.appendEvent(session("b", "two"), firstMessage);
    await store.clearAll();
    assert.deepEqual(await store.sessions(), []);
    assert.deepEqual(await store.loadEvents("a"), []);
    await store.appendEvent(session("c", "three"), firstMessage);
    assert.deepEqual((await store.sessions()).map((s) => s.id), ["c"]);
  });
});
