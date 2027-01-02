// Chat history: <dir>/index.json (the list) and <dir>/<id>.jsonl (one ChatEvent per line, replayed through the same
// reducer that rendered it live). Lives in the profile, not the Zotero data dir, so it is never synced or backed up with the library.
//
// The index and any log shortened by a rewind are written to a temporary file and moved into place.
// A list that cannot be read is set aside, never written over. The index is rewritten when a
// chat's entry says something new (a new chat, its title, its agent session) and when a message is sent or a turn ends
// (the "last used" time the history sorts by), not for every event of a streaming answer.
import type { ChatEvent, SavedSession } from "../types.ts";

// All main windows in this profile must serialize appends, rewinds and index changes on one queue.
const stores = new Map<string, ReturnType<typeof openStore>>();

export function createStore(dir: string) {
  const cached = stores.get(dir);
  if (cached) return cached;
  const store = openStore(dir);
  stores.set(dir, store);
  return store;
}

/** Display can skip corrupt records. A destructive edit needs every line to describe a known event. */
function parseEvent(line: string): ChatEvent {
  const ev: ChatEvent = JSON.parse(line);
  switch (ev?.t) {
    case "user": if (typeof ev.id === "string" && ev.id && typeof ev.text === "string" && Array.isArray(ev.chips)) return ev; break;
    case "notice": if (typeof ev.message === "string") return ev; break;
    case "session_title": if (typeof ev.title === "string") return ev; break;
    case "steer": if (typeof ev.turn === "string" && typeof ev.text === "string") return ev; break;
    case "turn_start":
    case "turn_end": if (typeof ev.turn === "string") return ev; break;
    case "thought":
    case "text": if (typeof ev.turn === "string" && typeof ev.delta === "string") return ev; break;
    case "tool": if (typeof ev.turn === "string" && typeof ev.id === "string") return ev; break;
    case "plan": if (typeof ev.turn === "string" && Array.isArray(ev.entries)) return ev; break;
    case "permission": if (typeof ev.turn === "string" && typeof ev.id === "string" && Array.isArray(ev.options)) return ev; break;
  }
  throw new Error("Invalid chat event");
}

function openStore(dir: string) {
  const index = PathUtils.join(dir, "index.json");
  const file = (id: string) => PathUtils.join(dir, `${id.replace(/[^A-Za-z0-9_-]/g, "_")}.jsonl`);
  let chain: Promise<unknown> = Promise.resolve();
  const serial = <T>(fn: () => Promise<T>): Promise<T> => {
    const run = chain.then(fn, fn);
    chain = run.catch(() => {});
    return run;
  };
  /** Each chat's entry as this store last wrote it (without the time): an event that changes none of it leaves the index alone. */
  const written = new Map<string, string>();
  const entryOf = (s: SavedSession) => JSON.stringify({ ...s, updatedAt: 0 });

  async function readIndex(): Promise<SavedSession[]> {
    let text: string;
    try {
      text = await IOUtils.readUTF8(index);
    } catch {
      return []; // no list yet
    }
    try {
      const sessions: unknown = JSON.parse(text).sessions;
      if (Array.isArray(sessions)) return sessions as SavedSession[];
    } catch { /* below */ }
    // Not a list we wrote whole (a crash mid-write, before writes were atomic; a disk error): keep it for whoever wants to
    // look, rather than replace every chat's entry with the one being saved now.
    await IOUtils.move(index, `${index}.unreadable-${Date.now()}`).catch(() => {});
    return [];
  }

  const replace = (path: string, text: string) => IOUtils.writeUTF8(path, text, { tmpPath: `${path}.tmp` });
  const writeIndex = (sessions: SavedSession[]) => replace(index, JSON.stringify({ sessions }));

  async function append(path: string, line: string): Promise<void> {
    try {
      await IOUtils.writeUTF8(path, line, { mode: "appendOrCreate" });
    } catch {
      // The folder is not there (the first chat, or history was cleared): make it, once.
      await IOUtils.makeDirectory(dir, { createAncestors: true, ignoreExisting: true });
      await IOUtils.writeUTF8(path, line, { mode: "appendOrCreate" });
    }
  }

  return {
    sessions: () => serial(async () => (await readIndex()).sort((a, b) => b.updatedAt - a.updatedAt)),

    loadEvents: (id: string) => serial(async (): Promise<ChatEvent[]> => {
      try {
        const text = await IOUtils.readUTF8(file(id));
        return text.split("\n").filter(Boolean).flatMap((l: string) => { try { return [JSON.parse(l) as ChatEvent]; } catch { return []; } });
      } catch {
        return [];
      }
    }),

    appendEvent: (session: SavedSession, ev: ChatEvent) => serial(async () => {
      const entry = entryOf(session);
      const same = written.get(session.id) === entry;
      // A window with the old ACP session must not append even a single delta after another window rewound it.
      const all = !same || ev.t === "user" || ev.t === "turn_end" ? await readIndex() : null;
      const i = all?.findIndex((s) => s.id === session.id) ?? -1;
      if (all && (all[i]?.revision ?? 0) !== (session.revision ?? 0)) throw new Error("Chat has changed");
      await append(file(session.id), JSON.stringify(ev) + "\n");
      if (!all) return;
      const next = { ...session, updatedAt: Date.now() };
      if (i >= 0) all[i] = next; else all.push(next);
      await writeIndex(all);
      written.set(session.id, entry);
    }),

    rewindSession(next: SavedSession, userId: string, expectedUsers: readonly string[]) {
      const session = { ...next };
      const expected = [...expectedUsers];
      return serial(async () => {
        // Unlike display/replay, editing must not skip a damaged line or treat a missing file as empty.
        const original: string = await IOUtils.readUTF8(index);
        const data: { sessions: SavedSession[] } = JSON.parse(original);
        const all = data.sessions;
        if (!Array.isArray(all)) throw new Error("Invalid chat index");
        const matches = all.filter((s) => s.id === session.id);
        const old = matches[0];
        if (!old || matches.length !== 1 || session.agentSessionId !== "" || session.revision !== (old.revision ?? 0) + 1) {
          throw new Error("Chat has changed");
        }
        const path = file(session.id);
        const text: string = await IOUtils.readUTF8(path);
        const lines = text.split("\n");
        if (lines.at(-1) === "") lines.pop();
        const events = lines.map(parseEvent);
        const ids = events.filter((ev) => ev.t === "user").map((ev) => ev.id);
        const cut = events.findIndex((ev) => ev.t === "user" && ev.id === userId);
        if (cut < 0 || new Set(ids).size !== ids.length || ids.length !== expected.length ||
          ids.some((id, i) => id !== expected[i])) throw new Error("Chat has changed");

        // Disconnect the old ACP session before shortening its log. An interrupted write must never
        // let the agent resume a conversation containing messages no longer shown in the panel.
        all[all.indexOf(old)] = session;
        await replace(index, JSON.stringify(data));
        written.delete(session.id);
        try {
          await replace(path, cut ? lines.slice(0, cut).join("\n") + "\n" : "");
        } catch (error) {
          await replace(index, original);
          throw error;
        }
        written.set(session.id, entryOf(session));
        return events.slice(0, cut);
      });
    },

    clearAll: () => serial(async () => {
      written.clear();
      await IOUtils.remove(dir, { recursive: true, ignoreAbsent: true });
    }),

    deleteSession: (id: string) => serial(async () => {
      written.delete(id);
      await IOUtils.remove(file(id), { ignoreAbsent: true });
      await writeIndex((await readIndex()).filter((s) => s.id !== id));
    }),

    /** A user rename: the new title and the lock that stops every automatic source. */
    renameSession: (id: string, title: string) => serial(async () => {
      const all = await readIndex();
      const i = all.findIndex((s) => s.id === id);
      const cur = i >= 0 ? all[i] : undefined;
      if (!cur) return;
      all[i] = { ...cur, title, titleLocked: true, updatedAt: Date.now() };
      written.delete(id);
      await writeIndex(all);
    }),
  };
}
