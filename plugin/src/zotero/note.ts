// "Save as note" (PanelHost.saveNote): an answer or a diagram as a Zotero note. A diagram's PNG becomes an embedded
// image the way Zotero's own note editor stores one: an attachment of the note (Zotero.Attachments.importEmbeddedImage,
// link mode "embedded image") referenced as <img data-attachment-key="KEY">, which the editor resolves when it opens.
import type { NoteRequest, SavedNote } from "../types.ts";
import { appendNoteHtml, noteHtml } from "../ui/note-html.ts";
import type { EditNote } from "./note-polish.ts";
import { openNoteSidebar } from "./note-sidebar.ts";
import { prefs } from "./settings.ts";
import type { ContextTracker } from "./context.ts";
import { openTarget, uriFor } from "./open.ts";
import { t } from "../i18n.ts";

/** Under the item the user is on (the open reader's parent, or the selected item, or a selected child's parent); else standalone, in the selected collection. */
function target(win: any, context: ContextTracker): { libraryID: number; parent: any | null; collection: any | null; paper?: any } {
  const reader = context.activeReader(win);
  const picked = reader ? reader._item : win.ZoteroPane?.getSelectedItems?.()[0];
  const source = picked?.isAnnotation?.() ? picked.parentItem : picked;
  const parent = source ? (source.isRegularItem() ? source : source.parentItem ?? null) : null;
  if (parent) return { libraryID: parent.libraryID, parent, collection: null, paper: parent };
  const pane = win.ZoteroPane;
  const collection = reader ? null : pane?.getSelectedCollections?.()?.[0] ?? null;
  const libraryID: number = picked?.libraryID ?? collection?.libraryID
    ?? (typeof pane?.getSelectedLibraryIDs === "function"
      ? pane.getSelectedLibraryIDs()[0]
      : pane?.getSelectedLibraryID?.() || undefined)
    ?? Zotero.Libraries.userLibraryID;
  // An unfiled PDF has no parent to put a child note under, but it still identifies the paper.
  return { libraryID, parent: null, collection, paper: source?.isPDFAttachment?.() ? source : null };
}

type Destination = ReturnType<typeof target>;

const paperKey = (to: Destination) => `notebooks.${to.libraryID}.paper.${to.paper.key}`;
const inPlace = (note: any, to: Destination) =>
  note?.isNote() && !note.deleted && (note.parentID || null) === (to.parent?.id ?? null);

/** Both saving and opening must resolve the same note. Titles are never identifiers. */
function linkedNote(to: Destination, key: string) {
  const id = prefs.get(key);
  if (!id) return null;
  const note = Zotero.Items.getByLibraryAndKey(to.libraryID, id);
  return note && inPlace(note, to) ? note : null;
}

export function currentPaperNote(win: any, context: ContextTracker) {
  if (!context.activeReader(win)?._item) return null;
  const to = target(win, context);
  if (!to.paper || to.paper.deleted) return null;
  const note = linkedNote(to, paperKey(to));
  if (!note) return null;
  return { async open() {
    if (await openNoteSidebar(win, note)) return;
    const pane = win.ZoteroPane;
    if (pane.openNote) await pane.openNote(note.id, { openInWindow: true });
    else if (pane.openNoteWindow) await pane.openNoteWindow(note.id);
    else await openTarget(win, { libraryID: to.libraryID, itemKey: note.key });
  } };
}

// The plugin loads one panel module for all main windows. Keep writes to one notebook in click order,
// including the very first two clicks, when there is no note key yet.
const pending = new Map<string, Promise<unknown>>();

export async function saveNote(win: any, context: ContextTracker, req: NoteRequest, edit?: EditNote): Promise<SavedNote> {
  const to = target(win, context);
  if (!Zotero.Libraries.get(to.libraryID)?.editable) throw new Error(t("note.readOnly"));
  if (!req.chat) return write(win, to, req);
  const key = to.paper ? paperKey(to) : `notebooks.${to.libraryID}.chat.${encodeURIComponent(req.chat.id)}`;
  const run = (pending.get(key) ?? Promise.resolve()).then(() => write(win, to, req, key, edit));
  const tail = run.catch(() => {});
  pending.set(key, tail);
  try { return await run; } finally { if (pending.get(key) === tail) pending.delete(key); }
}

async function write(win: any, to: Destination, req: NoteRequest, key?: string, edit?: EditNote): Promise<SavedNote> {
  const { libraryID, parent, collection } = to;
  const [edited, images] = await Promise.all([
    req.polish && edit ? edit(req.polish, req.markdown).catch(() => null) : null,
    typeof req.images === "function" ? req.images() : req.images,
  ]);
  const existing = key ? linkedNote(to, key) : null;
  const note = existing ?? new Zotero.Item("note");
  if (!existing) {
    note.libraryID = libraryID;
    if (parent) note.parentID = parent.id;
    else if (collection) note.addToCollection(collection.id);
  }
  const added: any[] = [];
  try {
    const keys: ({ key: string; width: number; height: number } | null)[] = [];
    if (images?.some(Boolean)) {
      if (!existing) await note.saveTx(); // embedded images require a note id
      for (const img of images) {
        if (!img) { keys.push(null); continue; }
        const att = await Zotero.Attachments.importEmbeddedImage({ blob: new win.Blob([img.data], { type: "image/png" }), parentItemID: note.id });
        added.push(att);
        keys.push({ key: att.key, width: img.width, height: img.height });
      }
    }
    // Flush the editor's debounced input, then queue behind its save before reading the old HTML.
    if (existing) {
      for (const editor of Zotero.Notes?._editorInstances ?? []) {
        if (editor.itemID === note.id) editor.saveSync?.();
      }
    }
    await Zotero.DB.executeTransaction(async () => {
      if (!Zotero.Libraries.get(libraryID)?.editable || parent?.deleted || (existing && !inPlace(note, to))) throw new Error(t("note.readOnly"));
      const before = existing ? note.getNote() : "";
      const topic = to.paper?.getDisplayTitle() || req.chat?.title || t("note.entry");
      const question = req.polish?.question.trim();
      const long = question && (question.length > 100 || question.includes("\n"));
      const fragment = noteHtml(edited?.markdown ?? req.markdown, {
        title: req.chat ? (before.trim() ? undefined : t("note.book", { title: topic })) : req.title,
        entry: req.chat ? {
          heading: edited?.heading || (long ? t("note.entry") : question || req.title || t("note.entry")),
          ...(!edited && long ? { question } : {}),
        } : undefined,
        image: (i) => keys[i] ?? null,
      });
      note.setNote(appendNoteHtml(before, fragment));
      await note.save();
    });
  } catch (e) {
    // Never erase a notebook on append failure. Remove only attachments created by this attempt.
    for (const att of added) await att.eraseTx().catch(() => {});
    if (!existing && note.id && !note.getNote()) await note.eraseTx().catch(() => {});
    throw e;
  }
  if (key && !existing) prefs.set(key, note.key);
  return { noteKey: note.key, ...(parent ? { itemKey: parent.key } : {}), uri: uriFor({ libraryID, itemKey: note.key }),
    ...(req.polish ? { polished: !!edited } : {}) };
}
