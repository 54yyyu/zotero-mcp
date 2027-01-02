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
  assert.deepEqual(await snapshot(), before, "side questions leave the main transcript, draft, tabs and host calls untouched");
  assert.deepEqual(p.errors, []);
  console.log("PASS side questions, selection, isolated context, consecutive turns, retry, cancellation and reopening");
} finally {
  await browser.close();
}
