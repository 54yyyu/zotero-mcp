// Build with node scripts/preview.mjs first. The host and all side replies are local fixtures.
import assert from "node:assert/strict";
import { openPanel, PW } from "./lib.mjs";

const { chromium } = await import(PW);
const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await openPanel(browser, { width: 420, height: 760, params: { ctx: "none", nohistory: 1, lang: "en-US" } });
  p.setDefaultTimeout(6000);
  await p.evaluate(() => {
    const { host, sim } = window.__zmc;
    sim.asides = [];
    sim.aborted = [];
    host.askSide = async ({ context, question, history }, signal) => {
      sim.asides.push({ context, question, history });
      if (question.startsWith("Hold")) return new Promise((_, reject) => {
        signal.addEventListener("abort", () => {
          sim.aborted.push(question);
          reject(new Error("side.cancelled"));
        }, { once: true });
      });
      if (question === "Retry" && sim.asides.filter(x => x.question === question).length === 1) {
        throw new Error("private diagnostic");
      }
      return history.length ? "Second reply" : "First reply **one** $x=1$";
    };
  });
  const main = p.locator(".cin");
  const turn = async (question, answer, index) => {
    await p.evaluate(text => { window.__zmc.sim.nextAnswer = text; }, answer);
    await main.fill(question);
    await main.press("Enter");
    await p.locator(".foot__aside").nth(index).waitFor();
  };
  const open = async index => {
    const pending = p.waitForEvent("popup");
    await p.locator(".foot__aside").nth(index).click();
    const w = await pending;
    w.setDefaultTimeout(6000);
    w.on("pageerror", e => p.errors.push(String(e)));
    await w.locator(".side-input").waitFor();
    return w;
  };
  const send = async (w, question) => {
    await w.locator(".side-input").fill(question);
    await w.locator(".side-input").press("Enter");
  };
  const requests = () => p.evaluate(() => window.__zmc.sim.asides);
  const snapshot = () => p.evaluate(() => {
    const { host, sim, shadow } = window.__zmc;
    return {
      store: [...host.store], prompts: sim.prompts, writes: sim.writes,
      draft: shadow.querySelector(".cin").value,
      tabs: [...shadow.querySelectorAll(".tabs__label")].map(t => t.textContent),
    };
  });

  await turn("Main question", "Observe the **column space** of the matrix.", 0);
  await turn("Unrelated question", "Do not include this turn.", 1);
  await main.fill("Unsent main draft");
  const before = await snapshot();
  await p.locator(".msg--assistant .md strong").evaluate(el => {
    const range = document.createRange();
    range.selectNodeContents(el);
    const s = window.getSelection();
    s.removeAllRanges();
    s.addRange(range);
  });
  const w = await open(0);
  assert.equal(await w.locator(".side-context__text").textContent(), "column space");
  assert.deepEqual(await requests(), [], "opening a window sends nothing");
  await send(w, "Explain");
  await w.locator(".side-answer math").waitFor();
  assert.equal(await w.locator(".side-answer strong").textContent(), "one");
  await send(w, "Example");
  await w.locator(".side-answer .md").nth(1).waitFor();
  assert.deepEqual(await requests(), [
    { context: "column space", question: "Explain", history: [] },
    { context: "column space", question: "Example", history: [{ question: "Explain", answer: "First reply **one** $x=1$" }] },
  ]);
  await send(w, "Hold until close");
  await w.locator(".side-stop").waitFor();
  await w.close({ runBeforeUnload: true });
  await p.waitForFunction(() => window.__zmc.sim.aborted.includes("Hold until close"));
  assert.deepEqual(await snapshot(), before);

  await p.evaluate(() => window.getSelection().removeAllRanges());
  const second = await open(0);
  const full = "Main question\n\nObserve the **column space** of the matrix.";
  assert.equal(await second.locator(".side-context__text").textContent(), full);
  assert.equal(await second.locator(".side-user").count(), 0);
  await send(second, "Retry");
  await second.locator(".side-retry").waitFor();
  assert.doesNotMatch(await second.locator(".side-error").textContent(), /private diagnostic/);
  await second.locator(".side-retry").click();
  await second.locator(".side-answer .md").waitFor();
  assert.equal(await second.locator(".side-user").count(), 1);
  const retry = { context: full, question: "Retry", history: [] };
  assert.deepEqual((await requests()).slice(-2), [retry, retry]);
  await send(second, "Hold until stop");
  await second.locator(".side-stop").click();
  await second.locator(".side-retry").waitFor();
  assert.deepEqual(await p.evaluate(() => window.__zmc.sim.aborted), ["Hold until close", "Hold until stop"]);
  await second.close();
  await p.evaluate(() => {
    const { host, sim } = window.__zmc;
    sim.files = [];
    host.extractPDF = async () => "PDF page 1";
    host.dropChips = async data => data.getData("zotero/item") ? [
      { id: "item:1", kind: "item", label: "Paper", ref: { libraryID: 1 }, auto: false, pinned: true },
    ] : [];
    host.sideSources = async chips => chips.map(c => c.kind === "item" ? { ...c, text: "Article body" } : c);
    host.askSide = async ({ question, attachments }) => {
      sim.files.push({ question, parts: attachments.map(c => c.image ? c.image.mime : c.text) });
      if (sim.files.length === 1) throw new Error("test retry");
      return "OK";
    };
  });
  const files = await open(0);
  await files.setViewportSize({ width: 320, height: 580 });
  const choose = async list => {
    const pending = files.waitForEvent("filechooser");
    await files.locator(".side-add").click();
    await (await pending).setFiles(list);
  };
  const tray = files.locator(".side-chips");
  await choose([{ name: "a.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-test") },
    { name: "b.txt", mimeType: "text/plain", buffer: Buffer.from("notes") }]);
  await tray.locator(".chip").nth(1).waitFor();
  await files.locator(".side-input").evaluate(async box => {
    const dt = new DataTransfer(), canvas = document.createElement("canvas");
    const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    dt.items.add(new File([png], "image.png", { type: "image/png" }));
    box.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
  });
  await tray.locator("img").waitFor();
  const drop = async (type, value) => files.locator(".side-compose").evaluate((area, [type, value]) => {
    const dt = new DataTransfer();
    dt.setData(type, value);
    area.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, [type, value]);
  await drop("zotero/item", "1");
  await tray.getByText("Paper").waitFor();
  await drop("text/plain", "dragged selection");
  await tray.locator(".chip").nth(4).waitFor();
  assert.ok(await files.locator(".side-compose").evaluate(el => el.scrollWidth <= el.clientWidth));
  await send(files, "Review");
  await files.locator(".side-retry").waitFor();
  await tray.getByRole("button", { name: "Remove a.pdf" }).click();
  await files.locator(".side-retry").click();
  await files.locator(".side-answer .md").waitFor();
  await send(files, "Again");
  await files.locator(".side-answer .md").nth(1).waitFor();
  const seen = await p.evaluate(() => window.__zmc.sim.files);
  const all = ["PDF page 1", "notes", "image/png", "Article body", "dragged selection"];
  assert.deepEqual(seen[0].parts, all);
  assert.deepEqual(seen[1], seen[0], "retry uses the attachments sent with the original question");
  assert.deepEqual(seen[2].parts, all.slice(1), "removed sources stay out of subsequent requests");
  await choose([{ name: "bad.zip", mimeType: "application/zip", buffer: Buffer.from("unknown") }]);
  await files.locator(".side-status").waitFor();
  assert.ok(await files.locator(".side-send").isDisabled());
  await files.locator(".side-status button").click();
  await files.close();
  const reopened = await open(0);
  assert.equal(await reopened.locator(".side-chips .chip").count(), 0);
  await reopened.close();
  assert.deepEqual(await snapshot(), before, "side questions leave the main transcript, draft, tabs and host calls untouched");
  assert.deepEqual(p.errors, []);
  console.log("PASS side questions, selection, isolated context, consecutive turns, retry, cancellation and reopening");
} finally {
  await browser.close();
}
