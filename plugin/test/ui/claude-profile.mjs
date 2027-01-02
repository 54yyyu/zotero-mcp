// Run after scripts/preview.mjs. All settings and credentials belong to the fake host.
import assert from "node:assert/strict";
import { openPanel, PW } from "./lib.mjs";

const { chromium } = await import(PW);
const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await openPanel(browser, { width: 352, height: 820, params: { ctx: "none", nohistory: 1, lang: "en-US" } });
  p.setDefaultTimeout(6000);
  await p.locator('button[aria-label="Settings"]').click();
  const radio = name => p.getByRole("radio", { name, exact: true });
  await radio("CLI settings").click();
  await p.getByText(/~\/.claude\/settings\.json/).first().waitFor();
  assert.equal(await radio("CLI settings").getAttribute("aria-checked"), "true");
  assert.equal(await p.locator('input[type="password"]').count(), 0);
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().auth["claude-code"]), "api-key");
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().claudeProfile), true);
  await radio("Antigravity").click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "antigravity");
  assert.equal(await radio("CLI settings").count(), 0);
  await radio("Claude Code").click();
  await radio("CLI settings").waitFor();
  assert.equal(await radio("CLI settings").getAttribute("aria-checked"), "true");
  await radio("API key").click();
  await p.locator('input[type="password"]').waitFor();
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().claudeProfile), false);
  await radio("Subscription").click();
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().auth["claude-code"]), "subscription");
  assert.deepEqual(p.errors, []);
  console.log("PASS Claude CLI settings, agent switching, API key and subscription");
} finally {
  await browser.close();
}
