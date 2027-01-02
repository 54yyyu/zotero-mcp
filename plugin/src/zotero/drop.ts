// What was dropped on the composer. Zotero writes two formats (read from its source, not guessed):
//   zotero/item        "12,34": item ids (itemTree, Zotero.Utilities.Internal.onDragItems)
//   zotero/annotation  JSON array of annotations, each with attachmentItemID added by the reader (reader.js)
import type { ContextChip } from "../types.ts";
import { MAX_FILE } from "../attachment-limits.ts";
import type { ContextTracker } from "./context.ts";
import { annotationType, itemLabel, refOf } from "./context.ts";
import { t } from "../i18n.ts";

const MAX = 10;
let seq = 0;

export async function dropChips(tracker: ContextTracker, data: DataTransfer): Promise<ContextChip[]> {
  const chips: ContextChip[] = [];

  const ids = (data.getData("zotero/item") || "").split(",").map(Number).filter(Boolean);
  if (ids.length > MAX) throw new Error("attach.count");
  for (const id of ids) {
    const it = Zotero.Items.get(id);
    if (!it || it.isAnnotation?.() || it.isNote?.()) continue;
    const shown = it.isAttachment() ? it.parentItem ?? it : it;
    chips.push({ id: `item:${it.key}`, kind: "item", label: itemLabel(shown), auto: false, pinned: true, ref: refOf(it) });
  }

  let dropped: any[] = [];
  try { dropped = JSON.parse(data.getData("zotero/annotation") || "[]"); } catch { /* not ours */ }
  if (!Array.isArray(dropped)) return chips;
  if (dropped.length + chips.length > MAX) throw new Error("attach.count");
  for (const a of dropped) {
    if (!Number.isSafeInteger(a?.attachmentItemID)) continue;
    const att = Zotero.Items.get(a.attachmentItemID);
    if (!att?.isAttachment()) continue;
    const ann = typeof a.id === "string" && a.id ? Zotero.Items.getByLibraryAndKey(att.libraryID, a.id) : null;
    if (ann?.isAnnotation?.() && ann.parentID === att.id) {
      const image = ann.annotationType === "image" ? await tracker.loadImage(ann, att) : null;
      if (image || ann.annotationType !== "image") {
        chips.push(tracker.annotationChip(ann, att, { auto: false, image }));
        continue;
      }
    }
    // An unsaved reader selection may carry its own PNG. Two successive drags
    // without annotation IDs must not replace one another in the composer.
    const page = String(a.pageLabel || "?");
    const own = { id: `drop:${++seq}`, auto: false, pinned: true, ref: { ...refOf(att), pageLabel: page } };
    if (a.type === "image") {
      if (typeof a.image !== "string") throw new Error("attach.failed");
      if (a.image.length > "data:image/png;base64,".length + 4 * Math.ceil(MAX_FILE / 3)) throw new Error("attach.size");
      const data = /^data:image\/png;base64,(iVBORw0KGgo[A-Za-z0-9+/]*={0,2})$/.exec(a.image)?.[1];
      if (!data) throw new Error("attach.failed");
      chips.push({ ...own, kind: "area", label: t("chip.areaPage", { page }), image: { mime: "image/png", data } });
    } else {
      const text = a.text || a.comment;
      if (typeof text === "string" && text.trim()) chips.push({ ...own, kind: "annotation", label: t("chip.annotationPage", { type: annotationType(a.type ?? "text"), page }), text });
    }
  }
  return chips;
}
