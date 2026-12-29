import { test } from "node:test";
import assert from "node:assert/strict";
import type { ChatEvent, PanelHost, SavedSession } from "../../src/types.ts";
import { historyInfo, paperKeys, readHistoryInfo } from "../../src/ui/history-info.ts";

const session: SavedSession = {
  id: "test", title: "My title", titleLocked: true, updatedAt: 1, backend: "codex", cwd: "", agentSessionId: "",
};
const question = (key: string): ChatEvent => ({
  t: "user", text: "compare", id: key, chips: [
    { kind: "item", id: key, label: "Title", ref: { libraryID: 1, itemKey: key } },
    { kind: "collection", id: "c", label: "Folder", ref: { libraryID: 1, collectionKey: "FOLDER01" } },
  ],
});

test("index all submitted references, later selections and split citations, once per library", () => {
  const group = { libraryID: 23, itemKey: "ARTICLE1", attachmentKey: "PDFTEST1" };
  const host = {
    paperTitle: () => null,
    citationRef: (uri: string) => uri === "zotero://open-pdf/groups/87/items/PDFTEST1" ? group : null,
  };
  const info = historyInfo(host, session, [
    question("ARTICLE1"), question("ARTICLE2"), question("ARTICLE1"),
    { t: "user", id: "s", text: "next", chips: [
      { kind: "selection", id: "excerpt", label: "p2", ref: { libraryID: 1, itemKey: "ARTICLE3", attachmentKey: "PDFTEST3" } },
    ] },
    { t: "thought", turn: "r", delta: "zotero://open-pdf/library/items/HIDDEN01" },
    { t: "text", turn: "r", delta: "see [source](zotero://open-" },
    { t: "text", turn: "r", delta: "pdf/groups/87/items/PDFTEST1?page=4)" },
  ]);
  assert.deepEqual([...info.keys], ["1:ARTICLE1", "1:ARTICLE2", "1:ARTICLE3", "1:PDFTEST3", "23:ARTICLE1", "23:PDFTEST1"]);
  assert.equal(info.title, session.title);
  assert.deepEqual(paperKeys(null), []);
  assert.deepEqual(paperKeys(group), ["23:ARTICLE1", "23:PDFTEST1"]);
});

test("reopening history reuses metadata, rewind and new turns refresh the set", async () => {
  let reads = 0;
  let log = [question("ARTICLE1"), question("ARTICLE2")];
  const host = { loadEvents: async () => { reads++; return log; }, paperTitle: () => null } as unknown as PanelHost;
  await readHistoryInfo(host, session);
  await readHistoryInfo(host, { ...session });
  assert.equal(reads, 1);
  log = log.slice(0, 1);
  const next = { ...session, revision: 1 };
  assert.deepEqual([...(await readHistoryInfo(host, next)).keys], ["1:ARTICLE1"]);
  log.push(question("ARTICLE3"));
  assert.deepEqual([...(await readHistoryInfo(host, { ...next, updatedAt: 2 })).keys], ["1:ARTICLE1", "1:ARTICLE3"]);
  assert.equal(reads, 3);
});
