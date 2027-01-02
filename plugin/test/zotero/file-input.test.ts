import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_FILE, MAX_TEXT } from "../../src/attachment-limits.ts";
import type { ContextChip } from "../../src/types.ts";
import { dropChips } from "../../src/zotero/drop.ts";
import type { ContextTracker } from "../../src/zotero/context.ts";
import { extractPDF, sideSources } from "../../src/zotero/file-input.ts";

const input = new File(["%PDF-1.7\nsynthetic"], "local.pdf", { type: "application/pdf" });

test("local PDFs go directly to Zotero's worker without a path, attachment ID or import", async () => {
  for (const modern of [true, false]) {
    const worker = {
      getStructuredDocumentText: modern ? () => {} : undefined,
      _enqueue: (work: () => Promise<unknown>) => work(),
      _query(action: string, data: { buf: ArrayBuffer; maxPages: null }, transfer: ArrayBuffer[]) {
        assert.equal(action, modern ? "pdf.getFulltext" : "getFulltext");
        assert.deepEqual(Object.keys(data), ["buf", "maxPages"]);
        assert.equal(data.maxPages, null);
        assert.strictEqual(data.buf, transfer[0]);
        assert.equal(new TextDecoder().decode(data.buf), "%PDF-1.7\nsynthetic");
        return { text: "First\fSecond\f" };
      },
    };
    Object.assign(globalThis, { Zotero: { PDFWorker: worker } });
    assert.equal(await extractPDF(input), "[p.1]\n\nFirst\n\n[p.2]\n\nSecond");
  }
});

test("invalid, empty and over-limit PDFs are not silently attached or truncated", async () => {
  let text = " \f ";
  Object.assign(globalThis, { Zotero: { PDFWorker: {
    _enqueue: (work: () => Promise<unknown>) => work(),
    _query: () => ({ text }),
  } } });
  await assert.rejects(extractPDF({ size: MAX_FILE + 1 } as File), /attach.size/);
  await assert.rejects(extractPDF(new File(["text"], "fake.pdf")), /attach.failed/);
  await assert.rejects(extractPDF(input), /attach.emptyPDF/);
  text = "a".repeat(MAX_TEXT + 1);
  await assert.rejects(extractPDF(input), /attach.long/);
});

function library() {
  const paper = {
    id: 1, libraryID: 2, key: "PAPER123", firstCreator: "Author",
    getDisplayTitle: () => "An example", getField: (f: string) => f === "abstractNote" ? "The abstract" : "",
    isRegularItem: () => true, isAttachment: () => false, getAttachments: () => [2, 3],
  };
  const pdf = (id: number) => ({
    id, libraryID: 2, key: "PDF0000" + id, parentItem: paper, isRegularItem: () => false,
    isPDFAttachment: () => true, isAttachment: () => true, getFilePathAsync: async () => "/local/path",
  });
  const items = [paper, pdf(2), pdf(3)];
  const read: number[] = [];
  const Items = {
    get: (id: number) => items.find(i => i.id === id),
    getByLibraryAndKey: (library: number, key: string) => items.find(i => i.libraryID === library && i.key === key),
  };
  const PDFWorker = { async getFullText(id: number) { read.push(id); return { text: "Paper text " + id }; } };
  Object.assign(globalThis, { Zotero: { Items, PDFWorker }, IOUtils: { stat: async () => ({ size: 123 }) } });
  return read;
}

const drop = (payload: Record<string, string>) =>
  dropChips({} as ContextTracker, { getData: (key: string) => payload[key] || "" } as DataTransfer);

test("a side question reads the explicitly dropped PDF and excludes ambient reader content and paths", async () => {
  const read = library();
  const [item, other] = await drop({ "zotero/item": "3,2" });
  assert.ok(item);
  assert.notEqual(item.id, other?.id, "PDFs under one paper can be attached separately");
  const automatic: ContextChip = { ...item, kind: "reader", auto: true, text: "Ambient context" };
  const sources = await sideSources([automatic, item]);
  assert.deepEqual(read, [3]);
  assert.equal(sources.length, 1);
  assert.equal(sources[0]?.text, "An example\nAuthor\nThe abstract\n[p.1]\n\nPaper text 3");
  assert.equal(item.text, undefined);
  const [paper] = await sideSources(await drop({ "zotero/item": "1" }));
  assert.ok(paper?.text?.includes("Paper text 2"));
  assert.deepEqual(read, [3, 2]);
});

test("successive reader selections keep their own text and PNG without adding the rest of the article", async () => {
  const read = library();
  const selection = (fields: object) => drop({ "zotero/annotation": JSON.stringify([{ attachmentItemID: 2, pageLabel: "3", ...fields }]) });
  const words = "abc".repeat(1800);
  const a = await selection({ type: "highlight", text: words });
  const b = await selection({ type: "highlight", text: "Next" });
  const png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
  const c = await selection({ type: "image", image: "data:image/png;base64," + png });
  const result = await sideSources([...a, ...b, ...c]);
  assert.deepEqual(read, []);
  assert.notEqual(result[0]?.id, result[1]?.id);
  assert.equal(result[0]?.text, words);
  assert.equal(result[2]?.ref.pageLabel, "3");
  assert.deepEqual(result[2]?.image, { mime: "image/png", data: png });
  await assert.rejects(selection({ type: "image", image: "file:///bad.png" }), /attach.failed/);
  await assert.rejects(sideSources([...a, { ...b[0]!, text: "x".repeat(MAX_TEXT) }]), /attach.long/);
  await assert.rejects(drop({ "zotero/item": Array(11).fill(1).join(",") }), /attach.count/);
});
