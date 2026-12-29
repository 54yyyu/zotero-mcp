// node test/ui/layout.mjs (ZMC_PLAYWRIGHT as in lib.mjs; ZMC_CHROMIUM may point to a local Chrome).
// Model Zotero's *outer* flex row as well as the shadow DOM: a composer can fit its own panel
// and still have its Send button outside the main window. No Zotero profile or agent is used.
import assert from "node:assert/strict";
import { build } from "esbuild";
import { PW, root } from "./lib.mjs";

const { chromium } = await import(PW);
const bundle = await build({
  stdin: {
    resolveDir: root,
    contents: `
      import { injectPanel } from "./src/zotero/inject.ts";
      import { STYLES } from "./src/ui/styles.ts";
      import { Composer } from "./src/ui/composer.ts";
      window.Zotero = { Reader: { _readers: [] }, Notifier: { registerObserver() {}, unregisterObserver() {} } };
      document.createXULElement = () => document.createElement("div");
      window.saved = [];
      window.inj = injectPanel(window, (root) => {
        window.sent = [];
        const composer = new Composer({
          onFirstFocus() {}, onSend: (text) => sent.push(text),
          dictate(ready, text) {
            let stop;
            const done = new Promise((resolve) => { stop = resolve; });
            queueMicrotask(() => { ready(); text("语音草稿"); });
            return { stop, done };
          },
        });
        composer.setChoices({
          backend: "codex", agents: [], fast: true, models: [], model: "Long model name 6.3 Astra",
          efforts: [{id: "medium", name: "Medium"}], effort: "medium",
          modes: [{id: "auto", name: "Auto review"}], mode: "auto",
        });
        composer.setContextFill({ pct: 35, used: 35, size: 100 });
        root.innerHTML = '<style>' + STYLES + '</style><div class="zmc" data-size="large"><div class="dock"></div></div>';
        root.querySelector(".dock").appendChild(composer.el);
        return { api: { focusComposer() {} }, setVisible() {}, dispose() { composer.dispose(); } };
      }, { get: () => 550, set: (_, w) => saved.push(w), json: () => ({}) });
      inj.show();
    `,
  },
  bundle: true, write: false,
});

const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await browser.newPage({ deviceScaleFactor: 1.5, viewport: { width: 1600, height: 760 } });
  await p.setContent(`<style>
    body { margin: 0; display: grid; overflow: hidden }
    #row { display: flex; min-width: 0; height: 100vh }
    #tabs-deck { min-width: 570px; flex-grow: 1 }
    #notes { min-width: 357px }
  </style><div id="row"><div id="tabs-deck"></div><div id="notes"></div></div>`);
  await p.addScriptTag({ content: bundle.outputFiles[0].text });
  const measure = () => p.evaluate(() => {
    const root = document.getElementById("zmc-root").shadowRoot;
    const panel = inj.panel.getBoundingClientRect();
    const rect = (s) => root.querySelector(s).getBoundingClientRect();
    // The Steer action is only present during an answer with a pending draft.
    const controls = [...root.querySelectorAll(".ctools button:not(.send--steer)")].map((b) => b.getBoundingClientRect());
    const effort = root.querySelector(".pick__e");
    return {
      width: panel.width, right: panel.right, left: panel.left, notes: document.getElementById("notes").getBoundingClientRect().right,
      visible: root.querySelector(".send--steer").hidden &&
        controls.every((r) => r.width > 0 && r.left >= panel.left && r.right <= panel.right),
      model: rect(".pick--model .pick__t").width, fullEffort: effort.scrollWidth <= effort.clientWidth,
      send: rect(".send").right, saved,
    };
  });
  for (const width of [1600, 1439, 1369, 1368, 1289, 1288, 1280, 1227, 1152, 980, 1600]) {
    await p.setViewportSize({ width, height: 760 });
    // Wait for the window resize event and ResizeObserver to deliver the new layout.
    await p.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const g = await measure();
    assert.equal(g.right, width, JSON.stringify(g));
    assert.equal(g.width, Math.min(550, Math.max(300, width - 927)));
    if (width >= 1227) assert.ok(g.left >= g.notes, "no overlap while three panes fit");
    assert.ok(g.visible && g.send < width && g.model > 0 && g.fullEffort, JSON.stringify(g));
    assert.deepEqual(g.saved, [], "fitting the viewport never overwrites the preferred width");
  }
  await p.setViewportSize({ width: 1280, height: 760 });
  await p.mouse.click((await measure()).left + 2, 120);
  assert.deepEqual((await measure()).saved, [], "touching the divider without dragging should not save a temporary fit");
  await p.evaluate(() => { document.getElementById("notes").hidden = true; });
  const before = await measure();
  assert.equal(before.width, 550, "closing Notes immediately returns the preferred width");
  await p.mouse.move(before.left + 2, 120);
  await p.mouse.down();
  await p.mouse.move(before.left + 52, 120);
  await p.mouse.up();
  assert.deepEqual((await measure()).saved, [500], "only a user drag changes the saved width");
  await p.evaluate(() => { inj.hide(); inj.show(); });
  assert.equal((await measure()).width, 500);
  await p.setViewportSize({ width: 1227, height: 760 });
  await p.evaluate(() => { document.getElementById("notes").hidden = false; });
  const input = p.locator(".cin");
  await input.fill("前文待替换后文");
  await input.evaluate((el) => el.setSelectionRange(2, 5));
  await p.locator(".mic").click({ timeout: 2000 });
  assert.equal(await p.locator(".send").isDisabled(), true);
  await input.press("Enter");
  assert.deepEqual(await p.evaluate(() => sent), [], "Enter must not send during capture");
  await p.locator('.mic[aria-pressed="true"]').click({ timeout: 2000 });
  assert.equal(await input.inputValue(), "前文语音草稿后文");
  assert.deepEqual(await p.evaluate(() => sent), [], "dictation must wait for a human to send");
  await p.locator(".send").click({ timeout: 2000 });
  assert.deepEqual(await p.evaluate(() => sent), ["前文语音草稿后文"]);
  console.log("PASS: three-pane fit, narrow windows, Notes toggle, drag and reopen at 150% scale, dictation draft");
} finally { await browser.close(); }
