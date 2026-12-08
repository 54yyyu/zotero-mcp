// Codex subscription limits in the composer: node test/ui/quota.mjs (build first: node scripts/preview.mjs).
import assert from "node:assert/strict";
import { launch, openPanel } from "./lib.mjs";

const browser = await launch("chromium");
try {
  const page = await openPanel(browser, { params: { backend: "codex", nohistory: 1 } });
  try {
    await page.waitForSelector(".ctools .quota");
    assert.equal(await page.locator(".quota").innerText(), "5h 77% · 1w 55%");
    assert.equal(await page.locator(".quota").evaluate((el) => el.scrollWidth <= el.clientWidth), true, "the compact quota is not clipped at the default panel width");
    assert.match(await page.locator(".quota").getAttribute("title"), /Codex[\s\S]*5 hours[\s\S]*One week[\s\S]*Resets/);
    assert.deepEqual(await page.locator(".quota").evaluate((el) => [el.previousElementSibling?.className, el.nextElementSibling?.className]), ["ctools__fill", "ctools__fill"]);
    const initialReads = await page.evaluate(() => window.__zmc.sim.quotaReads);
    await page.waitForTimeout(150);
    assert.equal(await page.evaluate(() => window.__zmc.sim.quotaReads), initialReads, "there is no polling");

    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const toggle = page.getByRole("switch", { name: /Show Codex usage limits/ });
    assert.equal(await toggle.isChecked(), true);
    await toggle.click();
    await page.waitForFunction(() => window.__zmc.host.getSettings().showCodexQuota === false);
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.hidden === true);
    assert.equal(await page.evaluate(() => window.__zmc.sim.quotaReads), initialReads, "turning the setting off does not read the endpoint");

    await page.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ showCodexQuota: true }));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "5h 77% · 1w 55%");
    const enabledReads = await page.evaluate(() => window.__zmc.sim.quotaReads);
    assert.equal(enabledReads, initialReads + 1);

    await page.evaluate(() => {
      const host = window.__zmc.host;
      window.__zmc.sim.setSettingsElsewhere({ auth: { ...host.getSettings().auth, codex: "api-key" } });
    });
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.hidden === true);
    await page.waitForTimeout(100);
    assert.equal(await page.evaluate(() => window.__zmc.sim.quotaReads), enabledReads, "API-key users never start a quota read");

    await page.evaluate(() => {
      const host = window.__zmc.host;
      window.__zmc.sim.setSettingsElsewhere({ auth: { ...host.getSettings().auth, codex: "subscription" } });
    });
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "5h 77% · 1w 55%");
    const subscriptionReads = await page.evaluate(() => window.__zmc.sim.quotaReads);
    assert.equal(subscriptionReads, enabledReads + 1);

    await page.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ backend: "pi" }));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.hidden === true);
    await page.waitForTimeout(100);
    assert.equal(await page.evaluate(() => window.__zmc.sim.quotaReads), subscriptionReads, "other agents never start a Codex quota read");

    await page.evaluate(() => {
      window.__quotaOriginal = window.__zmc.host.runtime.codexQuota.bind(window.__zmc.host.runtime);
      window.__zmc.host.runtime.codexQuota = () => new Promise((resolve, reject) => {
        window.__quotaResolve = resolve;
        window.__quotaReject = reject;
      });
      window.__zmc.sim.setSettingsElsewhere({ backend: "codex" });
    });
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "…");
    assert.equal(await page.locator(".quota").getAttribute("title"), "Loading…");
    await page.evaluate(() => window.__quotaResolve({ windows: [{ window: "5h", remainingPercent: 77 }, { window: "weekly", remainingPercent: 55 }] }));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "5h 77% · 1w 55%");

    await page.getByRole("button", { name: /5h 77% · 1w 55%.*Refresh usage limits/ }).click();
    assert.equal(await page.locator(".quota").isDisabled(), true);
    assert.equal(await page.locator(".quota").innerText(), "5h 77% · 1w 55%", "refresh keeps the last good values visible");
    await page.evaluate(() => window.__quotaReject(new Error("CLI offline")));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "Quota unavailable");
    assert.match(await page.locator(".quota").getAttribute("title"), /Failed: CLI offline[\s\S]*Refresh usage limits/);
    assert.equal(await page.locator(".quota").isDisabled(), false);

    await page.evaluate(() => { window.__zmc.host.runtime.codexQuota = window.__quotaOriginal; });
    await page.locator(".quota").click();
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "5h 77% · 1w 55%");

    await page.setViewportSize({ width: 300, height: 760 });
    assert.equal(await page.locator(".ctools").evaluate((el) => el.scrollWidth <= el.clientWidth), true, "the narrow toolbar does not overflow horizontally");
    await page.setViewportSize({ width: 420, height: 760 });

    await page.evaluate(() => {
      window.__quotaResolvers = [];
      window.__zmc.host.runtime.codexQuota = () => new Promise((resolve) => { window.__quotaResolvers.push(resolve); });
    });
    await page.locator(".quota").click();
    await page.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ backend: "pi" }));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.hidden === true);
    await page.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ backend: "codex" }));
    await page.waitForFunction(() => window.__quotaResolvers.length === 2);
    await page.evaluate(() => window.__quotaResolvers[1]({ windows: [{ window: "5h", remainingPercent: 77 }, { window: "weekly", remainingPercent: 55 }] }));
    await page.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "5h 77% · 1w 55%");
    await page.evaluate(() => window.__quotaResolvers[0]({ windows: [{ window: "5h", remainingPercent: 12 }, { window: "weekly", remainingPercent: 34 }] }));
    await page.waitForTimeout(100);
    assert.equal(await page.locator(".quota").innerText(), "5h 77% · 1w 55%", "a late answer from the old agent cannot replace the current agent's limits");

    const german = await openPanel(browser, { params: { backend: "codex", nohistory: 1, lang: "de-DE" } });
    try {
      await german.setViewportSize({ width: 361, height: 760 });
      await german.waitForSelector(".ctools .quota");
      await german.evaluate(() => {
        window.__zmc.sim.statuses = window.__zmc.sim.statuses.map((status) => status.id === "codex" ? { ...status, available: true, reason: undefined } : status);
      });
      await german.locator(".pick--model").click();
      await german.waitForSelector(".ctools .pick--mode:not([hidden])");
      await german.locator(".pick--model").click();
      await german.evaluate(() => {
        window.__zmc.shadow.querySelector(".cmeter").hidden = false;
        window.__zmc.host.runtime.codexQuota = () => new Promise((resolve, reject) => { window.__germanQuotaReject = reject; });
      });
      await german.locator(".quota").click();
      await german.evaluate(() => window.__germanQuotaReject(new Error("CLI offline")));
      await german.waitForFunction(() => window.__zmc.shadow.querySelector(".quota")?.textContent === "Kontingent nicht verfügbar");
      assert.equal(await german.locator(".ctools").evaluate((el) => el.scrollWidth <= el.clientWidth), true, "a long localized error shrinks instead of overflowing at 361px");
      assert.equal(await german.locator(".quota").evaluate((el) => el.scrollWidth > el.clientWidth), true, "the long localized error is visually truncated");
    } finally {
      await german.context().close();
    }
    assert.deepEqual(page.errors, []);
    console.log("PASS Codex subscription quota display, setting, authentication filtering and refresh");
  } finally {
    await page.context().close();
  }
} finally {
  await browser.close();
}
