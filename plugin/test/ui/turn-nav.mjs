// Run against the preview built by scripts/preview.mjs. Uses only the fake host.
import assert from "node:assert/strict";
import { openPanel, PW } from "./lib.mjs";

const { chromium } = await import(PW);
const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await openPanel(browser, { width: 300, dark: true, params: { ctx: "none", stress: 1 } });
  const rail = p.locator(".turn-nav");
  const marks = rail.locator(".turn-nav__item");
  const active = (n) => p.waitForSelector(`.turn-nav__item[data-turn="${n}"][aria-current="true"]`);
  const aligned = (i) => p.waitForFunction((n) => {
    const root = window.__zmc.shadow;
    const q = root.querySelectorAll(".msg--user")[n].getBoundingClientRect();
    const feed = root.querySelector(".feed").getBoundingClientRect();
    return q.top >= feed.top - 1 && q.top < feed.top + 32;
  }, i);
  const submit = async (i) => {
    await p.evaluate((n) => { window.__zmc.sim.nextAnswer = "Answer " + n + ". " + "Long text. ".repeat(120); }, i);
    await p.locator(".cin").fill("Question " + i);
    await p.locator(".cin").press("Enter");
  };
  assert.equal(await rail.isVisible(), false);
  for (let n = 1; n <= 3; n++) {
    await submit(n);
    await p.waitForFunction((k) => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === k, n);
  }
  await active(3);
  assert.equal(await marks.count(), 3);
  await marks.nth(1).hover();
  assert.equal(await p.locator(".turn-preview__question").innerText(), "Question 2");
  assert.match(await p.locator(".turn-preview__answer").innerText(), /^Answer 2/);
  assert.ok(await p.evaluate(() => {
    const root = window.__zmc.shadow;
    const rail = root.querySelector(".turn-nav").getBoundingClientRect();
    const preview = root.querySelector(".turn-preview").getBoundingClientRect();
    const feed = root.querySelector(".feed").getBoundingClientRect();
    return [...root.querySelectorAll(".msg")].every((e) => e.getBoundingClientRect().left >= rail.right)
      && preview.left >= rail.right && preview.right <= feed.right && preview.top >= feed.top && preview.bottom <= feed.bottom;
  }), "the narrow rail has its own gutter and the preview fits inside the panel");
  await marks.nth(1).click();
  await aligned(1);
  await active(2);
  await p.mouse.move(170, 240);
  await p.mouse.wheel(0, -50_000);
  await active(1);
  await p.locator(".jump").click();
  await active(3);

  await p.evaluate(() => { window.__zmc.sim.speed = 12; });
  await submit(4);
  await p.waitForSelector(".md--streaming");
  await marks.first().click();
  await aligned(0);
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === 4);
  await active(1);
  assert.ok(await p.locator(".feed").evaluate((f) => f.scrollTop < 3), "streaming did not pull the reader back down");
  await p.locator(".jump").click();
  await active(4);

  await p.locator('.hd [aria-label="New chat"]').click();
  assert.equal(await marks.count(), 0);
  assert.equal(await p.locator(".turn-preview").isVisible(), false);
  await p.locator('.hd [aria-label="History"]').click();
  await p.locator(".hrow__main", { hasText: "Long literature" }).click();
  await active(400);
  assert.equal(await marks.count(), 400);
  assert.equal(await rail.locator('[tabindex="0"]').count(), 1);
  await marks.last().focus();
  await p.keyboard.press("Home");
  await p.keyboard.press("ArrowDown");
  assert.match(await p.locator(".turn-preview__question").innerText(), /^Question 1:/);
  await p.keyboard.press("Enter");
  await active(2);
  await aligned(1);
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".turn-preview").isVisible(), false);
  assert.deepEqual(p.errors, []);
  console.log("PASS turn navigation, previews, scrolling, streaming, history, keyboard and 400 turns");
} finally { await browser.close(); }
