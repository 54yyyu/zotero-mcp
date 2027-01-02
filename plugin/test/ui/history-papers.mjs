// After node scripts/preview.mjs, run node test/ui/history-papers.mjs. All data stays in the preview.
import assert from "node:assert/strict";
import { openPanel, PW } from "./lib.mjs";

const { chromium } = await import(PW);
const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await openPanel(browser, { width: 390, height: 735, dark: true, params: { ctx: "none", nohistory: 1, lang: "en-US" } });
  p.setDefaultTimeout(6000);
  const comparison = "Compare the three experiments";
  const singles = ["Experiment A", "Experiment B", "Experiment C"];
  const other = "Another library";
  const all = [comparison, ...singles, other];
  await p.evaluate(({ comparison, singles, other }) => {
    const { host, sim } = window.__zmc;
    const chip = (letter, kind = "reader", libraryID = 1) => ({
      id: kind + ":" + libraryID + ":" + letter, kind, label: "Paper " + letter, auto: true, pinned: false,
      ref: { libraryID, itemKey: "ARTICLE" + letter, ...(kind === "reader" ? { attachmentKey: "PDFTEST" + letter } : {}) },
    });
    // Notify the same context listeners as a reader switch, including when History is already visible.
    sim.focusPaper = (letter, kind) => {
      host.currentContext = () => [chip(letter, kind)];
      sim.setContext("none");
    };
    const png = (width, height) => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#3a80bd";
      ctx.fillRect(0, 0, width, height);
      return canvas.toDataURL("image/png");
    };
    sim.imageCalls = [];
    sim.copies = [];
    sim.notebooks = { ARTICLEA: "First note", ARTICLEC: "Last note" };
    sim.noteOpens = [];
    host.currentPaperNote = () => {
      const item = host.currentContext().find(c => c.kind === "reader")?.ref.itemKey;
      const note = sim.notebooks[item];
      return note ? { async open() { sim.noteOpens.push(note); } } : null;
    };
    host.copyChatImage = src => {
      if (sim.failCopy) throw new Error("Clipboard unavailable");
      sim.copies.push(src);
    };
    host.chatImage = async (cwd, target, full) => {
      sim.imageCalls.push({ cwd, target, full });
      return full ? png(1600, 1200) : png(200, 150);
    };
    const save = (id, title, refs, picture = false) => {
      const meta = {
        id, title, titleLocked: true, backend: "claude-code", cwd: "/preview/" + id,
        agentSessionId: "agent-" + id, updatedAt: Date.now() - host.store.size * 1000,
      };
      const events = refs.flatMap((chips, i) => {
        const turn = id + "-turn-" + i;
        const delta = picture && i === refs.length - 1
          ? "**[View comparison figure](./output/figure%201.png)**" : "Result " + (i + 1);
        return [
          { t: "user", id: id + "-user-" + i, text: title + " step " + (i + 1), chips },
          { t: "turn_start", turn }, { t: "text", turn, delta }, { t: "turn_end", turn, stop: "end_turn" },
        ];
      });
      host.store.set(id, { meta, events });
    };
    save("comparison", comparison, [
      [chip("A")], [chip("B"), chip("A", "item")], [chip("C")], [chip("C"), chip("B")],
    ], true);
    singles.forEach((title, i) => save("paper-" + i, title, [[chip("ABC"[i])]]));
    save("other", other, [[chip("A", "reader", 9)]]);
    sim.focusPaper("A");
  }, { comparison, singles, other });

  const history = p.locator('.hd [aria-label="History"]');
  const search = p.locator(".hist__search input");
  const paperTitle = ".hist__paper .paper-chat .paper-chat__title";
  const allTitle = ".hist__all .hrow__main .hrow__t";
  const focus = (letter, kind = "reader") => p.evaluate(([letter, kind]) => window.__zmc.sim.focusPaper(letter, kind), [letter, kind]);
  const titles = async (selector, names) => {
    const expected = [...names].sort();
    await p.waitForFunction(({ selector, expected }) => {
      const actual = [...window.__zmc.shadow.querySelectorAll(selector)].map(n => n.textContent.trim()).sort();
      return actual.length === expected.length && expected.every((s, i) => s === actual[i]);
    }, { selector, expected });
    assert.deepEqual((await p.locator(selector).allTextContents()).map(s => s.trim()).sort(), expected);
  };
  await history.click();
  await titles(allTitle, all);
  const openNote = p.locator(".hist__open-note");
  for (const [i, letter] of [..."ABC"].entries()) {
    if (i) await focus(letter);
    await titles(paperTitle, [comparison, singles[i]]);
    await titles(allTitle, all);
    assert.equal(await p.locator(".hist__paper .paper-chat").filter({ hasText: comparison }).count(), 1);
    assert.equal(await openNote.isVisible(), letter !== "B");
    if (letter !== "B") await openNote.click();
  }
  assert.deepEqual(await p.evaluate(() => window.__zmc.sim.noteOpens), ["First note", "Last note"]);
  await focus("A", "item");
  assert.equal(await openNote.isVisible(), false);
  await titles(paperTitle, []);
  await titles(allTitle, all);
  await focus("B");
  await p.evaluate(() => { window.__zmc.sim.notebooks.ARTICLEB = "Second note"; });
  await focus("B");
  await openNote.focus();
  await openNote.press("Enter");
  assert.equal(await p.evaluate(() => window.__zmc.sim.noteOpens.at(-1)), "Second note");
  await p.evaluate(() => { delete window.__zmc.sim.notebooks.ARTICLEB; });
  await openNote.click();
  assert.equal(await openNote.isVisible(), false, "a stale button never opens a missing note");
  assert.equal(await p.evaluate(() => window.__zmc.sim.noteOpens.length), 3);
  await titles(paperTitle, [comparison, singles[1]]);
  await search.fill("three experiments");
  await titles(allTitle, [comparison]);
  await search.fill("");
  await titles(allTitle, all);
  await titles(paperTitle, [comparison, singles[1]]);
  await p.locator(".hist__paper .paper-chat").filter({ hasText: comparison }).click();
  await p.locator(".chat-image__thumb").waitFor();
  assert.equal(await p.locator(".msg--user").count(), 4);
  const request = { cwd: "/preview/comparison", target: "./output/figure%201.png", full: false };
  const calls = () => p.evaluate(() => window.__zmc.sim.imageCalls);
  assert.deepEqual(await calls(), [request], "opening a chat only requests the thumbnail");
  const copied = () => p.evaluate(async () => Promise.all(window.__zmc.sim.copies.map(async src => {
    const img = new Image();
    img.src = src;
    await img.decode();
    return [img.naturalWidth, img.naturalHeight];
  })));
  const open = async selector => {
    const popup = p.waitForEvent("popup");
    await p.locator(selector).click();
    const w = await popup;
    w.setDefaultTimeout(5000);
    return w;
  };
  const w = await open(".chat-image__thumb");
  const original = w.locator(".chat-image-view__image");
  await original.waitFor();
  assert.deepEqual(await original.evaluate(img => [img.naturalWidth, img.naturalHeight]), [1600, 1200]);
  assert.deepEqual(await calls(), [request, { ...request, full: true }]);
  assert.equal(await p.locator(".chat-image-view").count(), 0);
  await w.locator(".chat-image-view__actual").click();
  assert.equal(await original.evaluate(img => img.width), 1600);
  assert.ok(await w.locator(".chat-image-view__stage").evaluate(el => el.scrollWidth > el.clientWidth && el.scrollHeight > el.clientHeight));
  await w.locator(".chat-image-view__fit").click();
  assert.ok(await original.evaluate(img => img.width <= img.parentElement.clientWidth && img.height <= img.parentElement.clientHeight));
  await p.locator(".chat-image__copy").click();
  await p.waitForFunction(() => window.__zmc.sim.copies.length === 1);
  assert.deepEqual(await copied(), [[1600, 1200]], "copy the full image from the thumbnail");
  await history.click();
  await titles(paperTitle, [comparison, singles[1]]);
  await p.locator(".hist__all .hrow__main").filter({ hasText: singles[0] }).click();
  await p.locator(".cin").fill("draft while viewing the figure");
  await w.locator(".chat-image-view__copy").click();
  assert.deepEqual(await copied(), [[1600, 1200], [1600, 1200]]);
  assert.equal(await p.locator(".cin").inputValue(), "draft while viewing the figure");
  const closed = w.waitForEvent("close");
  // The window closes on keydown, before Playwright could send keyup.
  await w.keyboard.down("Escape").catch(error => { if (!w.isClosed()) throw error; });
  await closed;
  await history.click();
  await p.locator(".hist__all .hrow__main").filter({ hasText: comparison }).click();
  const second = await open(".chat-image__title");
  await second.locator(".chat-image-view__image").waitFor();
  await second.keyboard.press("Control+c");
  assert.deepEqual(await copied(), Array(3).fill([1600, 1200]));
  const done = second.waitForEvent("close");
  await second.locator(".chat-image-view__close").click();
  await done;
  await p.evaluate(() => { window.__zmc.sim.failCopy = true; });
  await p.locator(".chat-image__copy").click();
  await p.locator(".chat-image__copy").filter({ hasText: "That did not work" }).waitFor();
  assert.equal((await copied()).length, 3);
  assert.equal(await p.locator(".tabs__label").count(), 2, "reopening the same conversation keeps a single tab");

  await p.evaluate(() => Object.defineProperty(navigator, "clipboard", {
    configurable: true, value: { writeText: async text => { window.__zmc.sim.command = text; } },
  }));
  await history.click();
  await titles(paperTitle, [comparison, singles[1]]);
  const related = title => p.locator(".hist__paper .hrow").filter({ hasText: title });
  const edit = p.locator(".hist__paper .hrow__edit");
  await p.setViewportSize({ width: 300, height: 735 });
  const fits = () => p.locator(".hist__related").evaluate(el => el.scrollWidth <= el.clientWidth + 1);
  assert.ok(await fits(), "the compact row fits with all three actions");
  await related(comparison).locator(".hrow__cmd").click();
  await p.locator(".hist__paper .hrow__copied").waitFor();
  assert.match(await p.evaluate(() => window.__zmc.sim.command), /agent-comparison/);
  await related(comparison).locator(".hrow__ren").click();
  await edit.waitFor();
  assert.ok(await fits(), "save and cancel stay visible");
  assert.equal(await p.locator(".hrow__edit").count(), 1);
  await edit.fill("discard this change");
  await edit.press("Escape");
  await titles(paperTitle, [comparison, singles[1]]);
  const renamed = "A, B and C — combined results";
  await related(comparison).locator(".hrow__ren").click();
  await edit.fill(renamed);
  await edit.press("Enter");
  await titles(paperTitle, [renamed, singles[1]]);
  await titles(allTitle, [renamed, ...singles, other]);
  await p.locator(".tabs__label").filter({ hasText: renamed }).waitFor();
  await related(renamed).locator(".hrow__del").click();
  assert.ok(await fits(), "delete confirmation fits a narrow panel");
  assert.equal(await p.locator(".hrow--confirm").count(), 1, "only the selected section confirms deletion");
  await focus("C");
  await titles(paperTitle, [renamed, singles[2]]);
  assert.equal(await p.locator(".hrow--confirm").count(), 0, "switching papers cancels confirmation");
  await related(renamed).locator(".hrow__del").click();
  await p.locator(".hist__paper .hrow--confirm button").last().click();
  await titles(allTitle, [renamed, ...singles, other]);
  await related(renamed).locator(".hrow__del").click();
  await p.locator(".hist__paper .hrow--confirm .btn--danger").click();
  await p.waitForFunction(() => !window.__zmc.host.store.has("comparison"));
  await p.locator(".cin").waitFor();
  await history.click();
  await titles(allTitle, [...singles, other]);
  for (const [i, letter] of [..."ABC"].entries()) {
    await focus(letter);
    await titles(paperTitle, [singles[i]]);
  }
  assert.equal(await p.evaluate(() => window.__zmc.sim.prompts.length), 0);
  assert.deepEqual(p.errors, []);
  console.log("PASS paper history actions across papers and tabs, linked notes, non-modal image windows, full-size copy, keyboard and clipboard failure");
} finally {
  await browser.close();
}
