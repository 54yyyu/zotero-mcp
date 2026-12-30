// Isolated, empty profile with a custom test bridge. No account, network or existing notes needed.
async function main(ctx) {
  const { win, Zotero, plugin, sleep, waitFor, log } = ctx;
  const check = (x, msg) => { if (!x) throw Error(msg); };
  const panel = plugin.windows.get(win);
  const { host, bundle } = panel.ensure();
  const dir = ctx.env("ZMC_MOCK_DIR");
  check(dir && Zotero.Profile.dir === ctx.PathUtils.join(dir, "profile") && Zotero.DataDirectory.dir === ctx.PathUtils.join(dir, "data")
    && host.getSettings().backend === "custom" && !(await host.sessions()).length, "test profile required");
  const paper = async (title) => {
    const item = new Zotero.Item("journalArticle");
    item.setField("title", title);
    await item.saveTx();
    return item;
  };
  const pane = win.ZoteroPane;
  await waitFor(() => pane.itemsView && pane.collectionsView?.itemTreeView, "library initialized");
  await pane.itemsView.waitForLoad();
  const a = await paper("Paper A"), b = await paper("Paper B");
  const select = async (item) => {
    await pane.selectItem(item.id);
    await waitFor(() => pane.getSelectedItems()[0]?.id === item.id, "select " + item.id);
  };
  const chat = { id: "chat1", title: "Chat one" };
  const second = { id: "chat2", title: "Chat two" };
  const save = (markdown, where = chat, more = {}) => host.saveNote({
    chat: where, polish: { backend: "custom", question: "Example question" }, markdown, ...more,
  });
  const get = (saved) => Zotero.Items.getByLibraryAndKey(a.libraryID, saved.noteKey);
  await select(a);
  const other = await host.saveNote({title: "对话笔记 · Paper A", markdown: "Keep this user's note intact"});
  await select(a);
  const first = save("First marker", chat, { images: async () => { await sleep(600); return []; } });
  const next = save("Second marker $x^2$ [link](zotero://select/library/items/ABCD1234)", second);
  await select(b);
  const [r1, r2] = await Promise.all([first, next]);
  const note = get(r1);
  check(r1.noteKey === r2.noteKey && r1.noteKey !== other.noteKey && note.parentID === a.id, "cross-chat, click-time target");
  const html = note.getNote();
  check(html.includes("First marker") && html.indexOf("First marker") < html.indexOf("Second marker") &&
    html.includes('data-schema-version="9"') && html.includes('class="math"') && html.includes("ABCD1234"), "HTML, math and link");
  check(a.getNotes().length === 2 && get(other).getNote().includes("intact") && !get(other).getNote().includes("marker"), "unrelated same-title note");
  check(r1.polished === false && r2.polished === false && html.includes("Example question"), "original Q&A");
  log("Two clicks, two chats, one notebook. Other note preserved.");
  await select(b);
  const third = await save("Third marker");
  check(get(third).parentID === b.id && third.noteKey !== r1.noteKey, "different papers");
  // Replace both lookup and launch. No real CLI or paid request, even if the machine is signed in.
  const spawner = bundle.spawner;
  const { baseEnv, spawn } = spawner;
  let attempts = 0;
  const longQuestion = "Long question ".repeat(40) + "last word";
  try {
    spawner.baseEnv = async () => ({ CODEX_PATH: "fake-codex" });
    spawner.spawn = async () => {
      attempts++;
      return {
        pid: 0, write() {}, endInput() {}, async kill() {}, onStderr() {},
        onStdoutLine(cb) { cb(JSON.stringify({ type: "turn.failed", error: { message: "Quota exceeded" } })); },
        exited: Promise.resolve(1), drained: Promise.resolve(),
      };
    };
    const failed = await save("Unedited answer", chat, { polish: { backend: "codex", question: longQuestion } });
    check(attempts === 1 && failed.polished === false && failed.noteKey === third.noteKey &&
      get(failed).getNote().includes(longQuestion) && get(failed).getNote().includes("Unedited answer"), "quota fallback");
    log("Quota failure appends the full original Q&A once.");
  } finally {
    spawner.baseEnv = baseEnv;
    spawner.spawn = spawn;
  }
  await select(note);
  const editor = () => win.document.getElementById("zotero-note-editor")?._iframe?.contentDocument;
  const page = await waitFor(() => {
    const el = editor()?.querySelector(".ProseMirror");
    return el?.textContent.includes("Second marker") && el;
  }, "rendered notebook");
  const doc = editor();
  const range = doc.createRange();
  range.selectNodeContents(page.querySelector("p"));
  range.collapse(false);
  page.focus();
  const sel = doc.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
  doc.execCommand("insertText", false, " MANUAL-EDIT");
  check(page.textContent.includes("MANUAL-EDIT"), "typed in the real editor");
  const r3 = await save("After manual edit");
  check(r3.noteKey === r1.noteKey, "note selected");
  await sleep(1800);
  const kept = note.getNote();
  check(kept.includes("MANUAL-EDIT") && kept.includes("After manual edit") && kept.includes("Second marker"), "editor must keep both user edit and addition");
  await waitFor(() => editor()?.querySelector(".ProseMirror")?.textContent.includes("After manual edit"), "open editor refresh");
  log("Open editor keeps unsaved edits.");
  pane.itemsView.selection.clearSelection();
  await waitFor(() => !pane.getSelectedItems().length, "empty selection");
  const [s1, s2, s3] = await Promise.all([save("Standalone A"), save("Standalone B"), save("Unrelated", second)]);
  check(!get(s1).parentID && s1.noteKey === s2.noteKey && s1.noteKey !== s3.noteKey, "standalone per chat");
  check(get(s2).getNote().includes("Standalone A") && !get(s2).getNote().includes("Unrelated"), "standalone notes not mixed");
  log("Standalone notes grouped by chat.");
  await select(a);
  await host.appendEvent({ ...chat, titleLocked:true, backend:"custom", cwd:ctx.env("ZMC_DEFAULT_CHAT_FOLDER"), agentSessionId:"", updatedAt:Date.now() },
    { t:"user", id:"u", text:"A question from the panel", chips:[] });
  const session = (await host.sessions()).find(c => c.id === chat.id);
  for (const event of [{t:"turn_start",turn:"turn"}, {t:"text",turn:"turn",delta:"Panel answer"}, {t:"turn_end",turn:"turn",stop:"end_turn"}]) await host.appendEvent(session, event);
  panel.show();
  const root = await waitFor(() => win.document.getElementById("zmc-root")?.shadowRoot, "panel");
  const find = (s) => root.querySelector(s);
  (await waitFor(() => find(".hd > button:nth-child(3)"), "history")).click();
  (await waitFor(() => find(".hist__all .hrow__main"), "row")).click();
  (await waitFor(() => find(".foot__acts button:nth-child(2)"), "save answer")).click();
  const link = await waitFor(() => find(".foot .noteline .lnk"), "saved line");
  check(note.getNote().includes("Panel answer") && note.getNote().includes("A question from the panel"), "real footer wrote Q&A");
  link.click();
  await waitFor(() => pane.getSelectedItems()[0]?.id === note.id, "open same note");
  check(a.getNotes().length === 2 && b.getNotes().length === 1, "no extra notes");
  return { crossChat:true, crossPaper:true, editor:true, standalone:true, footer:find(".foot .noteline").textContent };
}
