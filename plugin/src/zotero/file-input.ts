// Local PDFs are read in memory. Only explicitly attached library items are
// expanded for a tool-free side question, never the reader's ambient context.
import type { ContextChip } from "../types.ts";
import { MAX_FILE, MAX_TEXT } from "../attachment-limits.ts";
import { markPages } from "./paper.ts";

function pdfText(result: { text?: string } | null): string {
  const text = result?.text ?? "";
  if (text.length > MAX_TEXT) throw new Error("attach.long");
  const { body } = markPages(text);
  if (!body) throw new Error("attach.emptyPDF");
  if (body.length > MAX_TEXT) throw new Error("attach.long");
  return body;
}

export async function extractPDF(file: File): Promise<string> {
  if (file.size > MAX_FILE) throw new Error("attach.size");
  const worker = Zotero.PDFWorker;
  let result;
  try {
    // Public getFullText requires a Zotero attachment ID. Queue the same worker
    // job directly for a File rather than importing it or writing a copy.
    // Zotero 10 added structured documents and namespaced its PDF actions.
    const action = worker.getStructuredDocumentText ? "pdf.getFulltext" : "getFulltext";
    result = await worker._enqueue(async () => {
      const buf = await file.arrayBuffer();
      if (!new TextDecoder().decode(buf.slice(0, 1024)).includes("%PDF-")) throw new Error();
      return worker._query(action, { buf, maxPages: null }, [buf]);
    }, true);
  } catch {
    throw new Error("attach.failed");
  }
  return pdfText(result);
}

async function paperText({ ref }: ContextChip): Promise<string> {
  const key = ref.attachmentKey ?? ref.itemKey;
  const target = key && Zotero.Items.getByLibraryAndKey(ref.libraryID, key);
  if (!target || target.deleted || !(target.isRegularItem() || target.isPDFAttachment())) throw new Error("attach.failed");
  const item = target.parentItem ?? target;
  const parts = [item.getDisplayTitle(), item.firstCreator, item.getField("date"),
    item.getField("DOI"), item.getField("abstractNote")].filter(Boolean);
  // Respect a specific dragged attachment, even if its parent has several PDFs.
  const pdf = target.isRegularItem()
    ? target.getAttachments().map((id: number) => Zotero.Items.get(id)).find((a: any) => a?.isPDFAttachment())
    : target;
  if (pdf) {
    const path = await pdf.getFilePathAsync().catch(() => null);
    if (!path) throw new Error("attach.failed");
    const stat = await IOUtils.stat(path).catch(() => null);
    if (!stat) throw new Error("attach.failed");
    if (stat.size > MAX_FILE) throw new Error("attach.size");
    const result = await Zotero.PDFWorker.getFullText(pdf.id, null, true).catch(() => null);
    if (!result) throw new Error("attach.failed");
    parts.push(pdfText(result));
  }
  return parts.join("\n");
}

export async function sideSources(chips: ContextChip[]): Promise<ContextChip[]> {
  const sources: ContextChip[] = [];
  let remaining = MAX_TEXT;
  for (const chip of chips) {
    if (chip.auto) continue;
    const text = chip.kind === "item" || chip.kind === "reader" ? await paperText(chip) : chip.text;
    remaining -= text?.length ?? 0;
    if (remaining < 0) throw new Error("attach.long");
    sources.push(text ? { ...chip, text } : chip);
  }
  return sources;
}
