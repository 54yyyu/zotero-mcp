import { test } from "node:test";
import assert from "node:assert/strict";
import { openTarget } from "../../src/zotero/open.ts";

/** A reader tab open on `pageIndex` (0-based), its view state as the PDF view reports it. */
function readerAt(itemID: number, pageIndex: number, pageLabel?: string) {
  return {
    itemID,
    _isTabClosed: false,
    _internalReader: { _state: { primaryViewStats: { pageIndex, pageLabel: pageLabel ?? String(pageIndex + 1), pagesCount: 10, canCopy: true } } },
  };
}

function mockZotero(reader: unknown) {
  const opened: { itemID: number; location: unknown }[] = [];
  (globalThis as Record<string, unknown>).Zotero = {
    Libraries: { userLibraryID: 1 },
    Items: { getByLibraryAndKey: () => ({ id: 42 }) },
    Reader: {
      _readers: reader ? [reader] : [],
      open: async (itemID: number, location: unknown) => { opened.push({ itemID, location }); return reader ?? null; },
    },
  };
  return opened;
}

test("a page citation navigates with pageNumber, supported by both PDF and Reading Mode views", async () => {
  let opened: { itemID: number; location: unknown } | null = null;
  (globalThis as Record<string, unknown>).Zotero = {
    Libraries: { userLibraryID: 1 },
    Items: { getByLibraryAndKey: () => ({ id: 42 }) },
    Reader: { open: async (itemID: number, location: unknown) => { opened = { itemID, location }; } },
  };

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3");

  assert.deepEqual(opened, { itemID: 42, location: { pageNumber: "3" } });
});

test("a citation of the page already open does not re-navigate", async () => {
  const opened = mockZotero(readerAt(42, 2, "3"));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3");

  assert.deepEqual(opened, [{ itemID: 42, location: undefined }]);
});

test("a citation of another page still navigates", async () => {
  const opened = mockZotero(readerAt(42, 2, "3"));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=7");

  assert.deepEqual(opened, [{ itemID: 42, location: { pageNumber: "7" } }]);
});

test("the page is compared by label when the label is not the plain number", async () => {
  const opened = mockZotero(readerAt(42, 1, "ii"));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=ii");

  assert.deepEqual(opened, [{ itemID: 42, location: undefined }]);
});

test("a reader with no view state yet still navigates", async () => {
  const opened = mockZotero({ itemID: 42, _isTabClosed: false });

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3");

  assert.deepEqual(opened, [{ itemID: 42, location: { pageNumber: "3" } }]);
});

/** A quote link's reader: the same state as readerAt, no PDF view (the words cannot be found), a spied navigate. */
function quoteReader(page: number, navigated: unknown[]) {
  const base = readerAt(42, page);
  return {
    ...base,
    _initPromise: Promise.resolve(),
    _internalReader: { ...base._internalReader, _lastView: null },
    navigate: async (location: unknown) => { navigated.push(location); },
  };
}

test("a missed quote on the page already open does not fall back to a page jump", async () => {
  const navigated: unknown[] = [];
  const opened = mockZotero(quoteReader(2, navigated));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3&quote=white%20applicants");

  assert.deepEqual(opened, [{ itemID: 42, location: undefined }]);
  assert.deepEqual(navigated, []);
});

test("a missed quote on a different page still falls back to a page jump", async () => {
  const navigated: unknown[] = [];
  const opened = mockZotero(quoteReader(2, navigated));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=7&quote=white%20applicants");

  assert.deepEqual(opened, [{ itemID: 42, location: undefined }]);
  assert.deepEqual(navigated, [{ pageNumber: "7" }]);
});

test("an annotation on the page already open still navigates to the annotation", async () => {
  const opened = mockZotero(readerAt(42, 2, "3"));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3&annotation=ANN00001");

  assert.deepEqual(opened, [{ itemID: 42, location: { annotationID: "ANN00001" } }]);
});

/** Give the reader a PDF view whose page labels are `labels`, as the view loads them. */
function withLabels(reader: ReturnType<typeof readerAt>, labels: string[]) {
  return {
    ...reader,
    _internalReader: { ...reader._internalReader, _lastView: { _pageLabels: labels, _pageLabelsPromise: Promise.resolve() } },
  };
}

test("a numeric citation naming another page's label still navigates", async () => {
  // roman-numeral front matter: the view resolves "2" to that label, not to the 2nd physical page
  const opened = mockZotero(withLabels(readerAt(42, 1, "ii"), ["i", "ii", "1", "2"]));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=2");

  assert.deepEqual(opened, [{ itemID: 42, location: { pageNumber: "2" } }]);
});

test("a number with no matching label still matches by the 1-based page number", async () => {
  const opened = mockZotero(withLabels(readerAt(42, 2, "1"), ["i", "ii", "1", "2"]));

  await openTarget({}, "zotero://open-pdf/library/items/ABCDEFGH?page=3");

  assert.deepEqual(opened, [{ itemID: 42, location: undefined }]);
});
