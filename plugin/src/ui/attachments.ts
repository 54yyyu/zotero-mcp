// Shared by the main composer and the temporary window. A failed batch never sends just part of a file.
import type { ContextChip, PanelHost } from "../types.ts";
import { t } from "../i18n.ts";
import { env } from "./dom.ts";
import { imageChip } from "./images.ts";
import { MAX_FILE, MAX_TEXT } from "../attachment-limits.ts";

const EXTENSIONS = [".pdf", ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".tex", ".log", ".bib", ".xml", ".yaml", ".yml", ".rst"];
let seq = 0;

export async function pickFiles(doc: Document, host: PanelHost): Promise<File[]> {
  if (host.pickFiles) {
    try { return await host.pickFiles(doc); }
    catch { throw new Error(t("attach.failed")); }
  }
  // Browser preview. Zotero uses its native multi-select dialog.
  const picker = doc.createElementNS("http://www.w3.org/1999/xhtml", "input") as HTMLInputElement;
  picker.type = "file";
  picker.multiple = true;
  picker.accept = ["image/*", ...EXTENSIONS].join(",");
  picker.hidden = true;
  (doc.body ?? doc.documentElement).append(picker);
  try {
    return await new Promise<File[]>(resolve => {
      picker.onchange = () => resolve(Array.from(picker.files ?? []));
      picker.oncancel = () => resolve([]);
      picker.click();
    });
  } finally { picker.remove(); }
}

function readableError(e: unknown): Error {
  const message = (e as { message?: string } | null)?.message;
  for (const key of ["attach.long", "attach.emptyPDF", "attach.size", "attach.count", "attach.format"] as const) {
    if (message === key) return new Error(t(key));
  }
  return new Error(t("attach.failed"));
}

function validate(chips: ContextChip[], side: boolean): void {
  const explicit = chips.filter(c => !c.auto);
  if (explicit.length > 10 || explicit.filter(c => c.image).length > 5) throw new Error("attach.count");
  const length = explicit.reduce((n, c) => n + (side || c.kind === "file" ? c.text?.length ?? 0 : 0), 0);
  if (length > MAX_TEXT) throw new Error("attach.long");
}

async function readFile(file: File, host: PanelHost): Promise<ContextChip> {
  if (file.size > MAX_FILE) throw new Error("attach.size");
  const name = file.name.split(/[\\/]/).pop()?.replace(/[\x00-\x1f\u202a-\u202e\u2066-\u2069]/g, "").trim() || t("chip.image");
  if (file.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif|avif)$/i.test(name)) {
    return imageChip(file, name);
  }
  let text: string;
  if (file.type === "application/pdf" || /\.pdf$/i.test(name)) {
    if (!host.extractPDF) throw new Error("attach.failed");
    text = await host.extractPDF(file);
    if (!text.trim()) throw new Error("attach.emptyPDF");
  } else if (EXTENSIONS.some(ext => name.toLowerCase().endsWith(ext)) || file.type === "text/plain") {
    if (file.size > MAX_TEXT * 4) throw new Error("attach.long");
    const bytes = new Uint8Array(await file.arrayBuffer());
    const encoding = bytes[0] === 255 && bytes[1] === 254 ? "utf-16le"
      : bytes[0] === 254 && bytes[1] === 255 ? "utf-16be" : "utf-8";
    text = new env.win.TextDecoder(encoding, { fatal: true }).decode(bytes);
    if (!text.trim() || text.includes("\0")) throw new Error("attach.failed");
  } else throw new Error("attach.format");
  return { id: "file:" + ++seq, kind: "file", label: name, text, auto: false, pinned: false, ref: { libraryID: 0 } };
}

export async function fileChips(files: File[], host: PanelHost, existing: ContextChip[], side = false): Promise<ContextChip[]> {
  const added: ContextChip[] = [];
  try {
    if (files.length > 10) throw new Error("attach.count");
    for (const file of files) {
      added.push(await readFile(file, host));
      validate([...existing, ...added], side);
    }
    return added;
  } catch (e) { throw readableError(e); }
}

/** Capture the drag payload before the first await. Library drags can also expose an OS file. */
export async function dropAttachments(
  data: DataTransfer, host: PanelHost, existing: ContextChip[], side = false,
): Promise<ContextChip[]> {
  const zotero = data.types.includes("zotero/item") || data.types.includes("zotero/annotation");
  const files = zotero ? [] : Array.from(data.files);
  const selected = side && !zotero && !files.length ? data.getData("text/plain").trim() : "";
  if (files.length) return fileChips(files, host, existing, side);
  try {
    let added = await host.dropChips(data);
    if (!added.length && selected) added = [{ kind: "selection", id: "selection:drop:" + ++seq,
      text: selected, label: t("chip.selection"), ref: { libraryID: 0 }, auto: false, pinned: false }];
    if (side && added.length && host.sideSources) added = await host.sideSources(added);
    validate([...existing, ...added], side);
    return added;
  } catch (e) { throw readableError(e); }
}
