import type { ChatEvent, ContextChip, PanelHost, SavedSession, ZoteroRef } from "../types.ts";
import { deriveDisplayTitle } from "./chat-title.ts";

export function paperKeys(ref?: ZoteroRef | null): string[] {
  if (!ref?.libraryID) return [];
  return [ref.itemKey, ref.attachmentKey].filter(Boolean).map(k => ref.libraryID + ":" + k);
}

/** Index the whole conversation, including papers first added on a later turn.
 * Keep only stable library-qualified identifiers and the display title. */
export function historyInfo(host: Pick<PanelHost, "paperTitle" | "citationRef">, s: SavedSession, events: readonly ChatEvent[]) {
  const keys = new Set<string>();
  const papers = new Map<string, ZoteroRef>();
  const links = new Set<string>();
  const add = (ref: ZoteroRef | null) => {
    const ids = paperKeys(ref);
    if (!ref || !ids.length) return;
    for (const id of ids) keys.add(id);
    if (ref.itemKey) papers.set(ids[0]!, ref);
  };
  const scan = (text: string) => {
    for (const m of text.matchAll(/zotero:\/\/(?:open-pdf|select)\/(?:library|groups\/\d+)\/items\/[A-Z0-9]{8}\b/g)) links.add(m[0]);
  };
  let answer = "";
  for (const ev of events) {
    if (ev.t === "user") {
      scan(answer);
      answer = "";
      scan(ev.text);
      for (const chip of ev.chips ?? []) {
        if (chip.kind !== "image" && chip.kind !== "collection") add(chip.ref);
      }
    } else if (ev.t === "text") answer += ev.delta;
  }
  scan(answer);
  for (const uri of links) {
    try { add(host.citationRef?.(uri) ?? null); }
    catch { /* A library that no longer exists must not hide the other references. */ }
  }
  let paper: string | undefined;
  if (papers.size === 1 && !s.titleLocked && (s.titleSource ?? "agent") === "agent") {
    const ref = papers.values().next().value!;
    const item: ContextChip = { id: ref.itemKey!, kind: "item", label: "", ref, pinned: false, auto: false };
    try { paper = host.paperTitle([item]) ?? undefined; } catch { /* Missing item: use the transcript. */ }
  }
  return { keys, title: deriveDisplayTitle(s, events, paper) };
}

type Info = ReturnType<typeof historyInfo>;
const cache = new WeakMap<PanelHost, Map<string, { version: string; info: Info }>>();

export async function readHistoryInfo(host: PanelHost, s: SavedSession): Promise<Info> {
  let entries = cache.get(host);
  if (!entries) cache.set(host, entries = new Map());
  const version = JSON.stringify([s.updatedAt, s.revision, s.title, s.titleLocked, s.titleSource]);
  const old = entries.get(s.id);
  if (old?.version === version) return old.info;
  const info = historyInfo(host, s, await host.loadEvents(s.id));
  entries.set(s.id, { version, info });
  return info;
}
