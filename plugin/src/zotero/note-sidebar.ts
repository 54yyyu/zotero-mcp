/** Open the linked paper note in Zotero's reader pane. Older builds can fall back to a note window. */
export async function openNoteSidebar(win: any, note: any): Promise<boolean> {
  try {
    const tabs = win.Zotero_Tabs;
    const pane = win.ZoteroContextPane;
    const context = pane?.context;
    if (tabs?.selectedType !== "reader" || !context || !note?.id || note.deleted) return false;
    const tabID = tabs.selectedID;
    const attachment = Zotero.Reader.getByTabID(tabID)?._item;
    const notes = context._getCurrentNotesContext?.();
    if (!attachment || attachment.libraryID !== note.libraryID || notes?.libraryID !== note.libraryID
      || (attachment.parentID || null) !== (note.parentID || null)
      || !notes.switchToTab || !notes._setPinnedNote) return false;

    if (pane.collapsed) pane.collapsed = false;
    context.mode = "notes";
    pane.sidenav?.render?.();
    // Zotero skips tab changes while the item details pane is showing. Restore the
    // selected PDF's editor before deciding whether to pin a new one.
    notes.switchToTab(tabID);
    const reuse = pane.activeEditor?.item?.id === note.id;
    if (!reuse) {
      // _setPinnedNote always appends a child editor. Use Zotero's own save-and-return
      // action when this tab already has one, leaving other tabs' editors intact.
      if (notes.mode === "childNote") notes._handleNoteEditorReturn();
      notes._setPinnedNote(note);
    }
    const editor = pane.activeEditor;
    if (editor?.item?.id !== note.id) return false;
    // _setPinnedNote already focuses new editors. Refocusing an existing editor
    // also waits for its iframe, which can fail to finish loading.
    const ready = reuse ? editor.focus() : editor._initPromise;
    if (ready) {
      let timer: number | undefined;
      try {
        return await Promise.race([
          ready.then(() => true),
          new Promise<boolean>(resolve => { timer = win.setTimeout(() => resolve(false), 10000); }),
        ]);
      } finally {
        win.clearTimeout(timer);
      }
    }
    return true;
  } catch (e) {
    Zotero.debug(`zotero-chat: unable to open note in reader sidebar: ${e}`);
    return false;
  }
}
