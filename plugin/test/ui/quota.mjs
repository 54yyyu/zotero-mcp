// Run after building the preview with node scripts/preview.mjs.
import assert from "node:assert/strict";
import { launch, openPanel } from "./lib.mjs";

const browser = await launch("chromium");
try {
  const page = await openPanel(browser, { params: { backend: "codex", nohistory: 1 } });
  const button = page.locator(".ctools .quota");
  const reads = () => page.evaluate(() => window.__zmc.sim.quotaReads);
  const settings = (patch) => page.evaluate((patch) => window.__zmc.sim.setSettingsElsewhere(patch), patch);
  const auth = (mode) => page.evaluate((mode) => {
    const { host, sim } = window.__zmc;
    sim.setSettingsElsewhere({ auth: { ...host.getSettings().auth, codex: mode } });
  }, mode);
  await button.waitFor({ state: "attached" });
  assert.equal(await button.isHidden(), true);
  assert.equal(await reads(), 0, "opening the default Codex panel never reads quota");

  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const toggle = page.getByRole("switch", { name: "Codex quota left" });
  assert.equal(await toggle.isChecked(), false);
  await toggle.click();
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await button.waitFor();
  assert.equal(await reads(), 0, "opt-in only reveals the button");

  await button.focus();
  await button.press("Enter");
  await button.filter({ hasText: "5h 77% · 7d 55%" }).waitFor();
  assert.equal(await reads(), 1);
  assert.match(await button.getAttribute("title"), /Codex quota left/);
  assert.equal(await button.evaluate(el => el.firstChild.scrollWidth <= el.firstChild.clientWidth), true);

  for (const width of [300, 361]) {
    await page.setViewportSize({ width, height: 760 });
    assert.ok(await page.locator(".ctools").evaluate(el => el.scrollWidth <= el.clientWidth), "toolbar fits at " + width);
  }
  await auth("api-key");
  await button.waitFor({ state: "hidden" });
  await auth("subscription");
  await button.filter({ hasText: "Codex quota left" }).waitFor();
  await settings({ backend: "pi" });
  await button.waitFor({ state: "hidden" });
  await settings({ backend: "codex" });
  await button.waitFor();
  assert.equal(await reads(), 1, "switching agent or auth never requests quota");

  await page.evaluate(() => {
    const { runtime } = window.__zmc.host;
    window.originalQuota = runtime.codexQuota;
    window.pendingQuota = [];
    runtime.codexQuota = () => new Promise((resolve, reject) => window.pendingQuota.push({ resolve, reject }));
  });
  await button.click();
  assert.ok(await button.isDisabled());
  await settings({ showCodexQuota: false });
  await button.waitFor({ state: "hidden" });
  await settings({ showCodexQuota: true });
  await button.click();
  await page.evaluate(() => window.pendingQuota[0].resolve({ fiveHour: 1, weekly: 2 }));
  assert.equal(await button.isDisabled(), true, "stale requests cannot unlock the current read");
  assert.doesNotMatch(await button.innerText(), /1%/);
  await page.evaluate(() => window.pendingQuota[1].reject(new Error("CLI offline")));
  await button.filter({ hasText: "Try again" }).waitFor();
  assert.match(await button.getAttribute("title"), /CLI offline/);
  await page.evaluate(() => { window.__zmc.host.runtime.codexQuota = window.originalQuota; });
  await button.click();
  await button.filter({ hasText: "5h 77% · 7d 55%" }).waitFor();
  assert.equal(await reads(), 2, "retry runs a fresh read");
  assert.deepEqual(page.errors, []);
  console.log("PASS opt-in quota, click-only reads, keyboard, auth, backend, retry, stale response and narrow widths");
} finally {
  await browser.close();
}
