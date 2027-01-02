// Throwaway profile only. Opens two PDFs and their native sidebar editors without calling a model.
async function main(ctx) {
  const { win, plugin, Zotero, waitFor, sleep, log } = ctx;
  const check = (ok, label) => { if (!ok) throw Error(label); };
  const panel = plugin.windows.get(win);
  const host = panel.ensure().host;
  const dir = ctx.env("ZMC_MOCK_DIR");
  check(dir && Zotero.Profile.dir === ctx.PathUtils.join(dir, "profile") && Zotero.DataDirectory.dir === ctx.PathUtils.join(dir, "data")
    && ctx.env("ZMC_TEST_PDF") && !(await host.sessions()).length, "test library required");
  await waitFor(() => win.ZoteroPane.itemsView && win.ZoteroPane.collectionsView?.itemTreeView, "library ready");
  const tabs = win.Zotero_Tabs;
  const paper = async (title) => {
    const parent = new Zotero.Item("journalArticle");
    parent.setField("title", title);
    await parent.saveTx();
    const pdf = await Zotero.Attachments.importFromFile({ file: Zotero.File.pathToFile(ctx.env("ZMC_TEST_PDF")), parentItemID: parent.id });
    await Zotero.Reader.open(pdf.id);
    await waitFor(() => host.currentReader()?.itemKey === parent.key, "reader " + title);
    return { parent, tab: tabs.selectedID };
  };
  const a = await paper("Reading A");
  panel.show();
  const root = await waitFor(() => win.document.getElementById("zmc-root")?.shadowRoot, "panel");
  const $ = s => root.querySelector(s);
  (await waitFor(() => $(".hd > button:nth-child(3)"), "history")).click();
  const btn = () => $(".hist__open-note");
  const shown = () => !!btn()?.getClientRects().length;
  await waitFor(() => $(".hist__paper")?.getClientRects().length, "paper history");
  check(!shown(), "no button before first save");
  const save = async (title) => {
    const r = await host.saveNote({ chat: { id: "demo", title: "Example" }, title, markdown: "Content for " + title });
    return Zotero.Items.getByLibraryAndKey(Zotero.Libraries.userLibraryID, r.noteKey);
  };
  const n1 = await save("First");
  await waitFor(shown, "button after first save in the same reader");
  const pane = win.ZoteroContextPane;
  const windows = note => Zotero.Notes._editorInstances.filter(e => e.itemID === note.id && e.viewMode === "window");
  const open = async (note, tab) => {
    await waitFor(() => shown() && !btn().disabled, "open enabled");
    btn().click();
    await waitFor(() => !pane.collapsed && pane.context.mode === "notes"
      && pane.activeEditor?.getCurrentInstance()?.itemID === note.id
      && pane.activeEditor.getBoundingClientRect().width > 0 && !btn().disabled, "sidebar editor " + note.key);
    check(tabs.selectedID === tab && $(".zmc").dataset.view === "history" && shown(), "PDF and history stay open");
    check(!windows(note).length, "no separate note window");
    const deck = pane.context._getCurrentNotesContext().tabNotesDeck;
    const editors = [...deck.children].filter(el => el.getAttribute("data-tab-id") === tab);
    check(editors.length === 1 && editors[0].contains(pane.activeEditor), "one editor bound to this PDF");
    return pane.activeEditor;
  };
  pane.collapsed = true;
  const first = await open(n1, a.tab);
  check(await open(n1, a.tab) === first, "repeated click focuses same editor");
  log("First paper opens in the native sidebar.");
  pane.context.mode = "item";
  const b = await paper("Reading B");
  await waitFor(() => !shown(), "unrelated paper hides button");
  const manual = await host.saveNote({ title: "对话笔记 · Reading B", markdown: "unrelated" });
  check(!shown(), "manual title ignored");
  const n2 = await save("Second");
  check(manual.noteKey !== n2.key, "different note");
  check(await open(n2, b.tab) !== first, "second paper gets its own sidebar editor");
  const unrelated = Zotero.Items.getByLibraryAndKey(n2.libraryID, manual.noteKey);
  check(!Zotero.Notes._editorInstances.some(e => e.itemID === unrelated.id), "never opens unrelated note");
  // Simulate the reader manually choosing another child note in this same tab.
  const notes = pane.context._getCurrentNotesContext();
  notes._handleNoteEditorReturn();
  notes._setPinnedNote(unrelated);
  await waitFor(() => pane.activeEditor?.getCurrentInstance()?.itemID === unrelated.id
    && pane.activeEditor._iframe?.contentDocument?.querySelector(".ProseMirror")?.textContent.includes("unrelated"), "manual choice");
  const before = unrelated.getNote();
  await open(n2, b.tab);
  check(unrelated.getNote() === before, "switching to the linked notebook preserves the manual note");
  tabs.select(a.tab);
  await waitFor(() => host.currentReader()?.itemKey === a.parent.key, "switch back");
  check(await open(n1, a.tab) === first, "back to first");
  tabs.select("zotero-pane");
  await waitFor(() => !shown() && $(".hist__paper")?.hidden, "library hides the entire section");
  tabs.select(a.tab);
  await waitFor(shown, "first note still linked");
  check(a.parent.getNotes().length === 1 && b.parent.getNotes().length === 2, "open did not create notes");
  const moved = await save("Third");
  check(moved.id === n1.id, "save after opening uses original notebook");
  moved.parentID = b.parent.id;
  await moved.saveTx();
  await waitFor(() => !shown(), "moved note hidden");
  tabs.select(b.tab);
  await waitFor(shown, "second paper still linked");
  n2.deleted = true;
  await n2.saveTx();
  await waitFor(() => !shown(), "trashed note hidden");
  await sleep(200);
  return { twoReaders: true, nativeSidebar: true, independentEditors: true, refocus: true, movedHidden: true, trashHidden: true, emptyHidden: true };
}
