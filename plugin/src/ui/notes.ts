// The host captures the selected paper before invoking the PNG renderer. The footer reports whether
// this entry was edited, kept as written or could not be saved.
import type { NoteRequest, SavedNote } from "../types.ts";
import { noteDiagrams } from "./note-html.ts";
import { clip, errMessage, h, icon } from "./dom.ts";
import { t } from "../i18n.ts";

/** An answer's markdown as a note request; diagram.ts is loaded only when the answer has a drawing. */
export function answerNote(markdown: string, question?: string): NoteRequest {
  const srcs = noteDiagrams(markdown);
  const images = () => import("./diagram.ts").then((d) => Promise.all(srcs.map((s) => d.pngOf(s.src, undefined, s.lang).catch(() => null))));
  return { markdown, ...(question?.trim() ? { title: clip(question, 100) } : {}), ...(srcs.length ? { images } : {}) };
}

export type NoteState = { ok: SavedNote } | { err: string };

/** Runs `save`, and hands back the state for the line. */
export async function trySave(save: () => Promise<SavedNote>): Promise<NoteState> {
  try { return { ok: await save() }; } catch (e) { return { err: errMessage(e) }; }
}

export const savedLabel = (note: SavedNote): string =>
  t(note.polished === undefined ? "note.saved" : note.polished ? "note.polished" : "note.original");

export function noteLine(s: NoteState, open: (uri: string) => void): HTMLElement {
  if ("err" in s) return h("div.noteline.noteline--err", { role: "alert" }, icon("warn"), h("span", null, t("note.saveFailed", { error: s.err })));
  const uri = s.ok.uri;
  return h("div.noteline", { role: "status" }, icon("check"), h("span", null, savedLabel(s.ok)),
    h("button.lnk", { type: "button", title: t("note.show"), onclick: () => open(uri) }, t("common.open")));
}
