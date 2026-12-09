import { test } from "node:test";
import assert from "node:assert/strict";
import { openTarget } from "../../src/zotero/open.ts";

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
