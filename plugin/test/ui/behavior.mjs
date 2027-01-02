// Behaviour checks in a real browser against the fake host: node test/ui/behavior.mjs [--browser webkit]
// (build first: node scripts/preview.mjs). Exits non-zero on the first failure.
import assert from "node:assert/strict";
import { launch, openPanel } from "./lib.mjs";
import { XSS_CORPUS } from "./corpus.ts";
import { HOSTILE } from "../../src/ui/fake-diagrams.ts";

const browserName = process.argv.includes("--browser") ? process.argv[process.argv.indexOf("--browser") + 1] : "chromium";
const browser = await launch(browserName);
let n = 0;
const test = async (name, fn, opts) => {
  const page = await openPanel(browser, opts);
  try { await fn(page); console.log("PASS", name); n++; }
  catch (e) { console.error("FAIL", name, "\n", e); await page.screenshot({ path: `preview/shots/FAIL-behavior-${name.replace(/\W+/g, "-")}.png` }); process.exitCode = 1; }
  assert.deepEqual(page.errors, [], `page errors in ${name}`);
  await page.context().close();
};
const send = async (p, text) => { await p.locator(".cin").fill(text); await p.locator(".cin").press("Enter"); };
const done = (p, state = "end_turn") => p.waitForSelector(`.msg--assistant[data-state="${state}"]`, { timeout: 8000 });
const sim = (p, fn, arg) => p.evaluate(fn, arg);
/** What sticks out of the panel or scrolls sideways (wide blocks that scroll by design are left out). */
const OVERFLOW = () => {
  const root = window.__zmc.shadow;
  const app = root.querySelector(".zmc").getBoundingClientRect();
  const out = [];
  for (const el of root.querySelectorAll(".zmc *")) {
    if (el.closest(".md-table, .code pre, .math--display, .sd__pre, .fixlog, .thought__body, svg, [hidden]") || el.tagName === "svg") continue;
    const r = el.getBoundingClientRect();
    if (r.width && r.right > app.right + 1) out.push(`${el.tagName.toLowerCase()}.${el.className}`);
    if (r.width && r.left < app.left - 1) out.push(`left:${el.tagName.toLowerCase()}.${el.className}`);
  }
  for (const s of root.querySelectorAll(".feed, .vw__body, .wel, .composer, .hd, .dock")) if (s.scrollWidth > s.clientWidth + 1) out.push(`scrollX:${s.className}`);
  return [...new Set(out)];
};

await test("enter sends, shift+enter adds a line, the draft clears", async (p) => {
  await p.locator(".cin").fill("line one");
  await p.locator(".cin").press("Shift+Enter");
  await p.keyboard.type("line two");
  assert.equal(await p.locator(".cin").inputValue(), "line one\nline two");
  await p.locator(".cin").press("Enter");
  await done(p);
  assert.equal(await p.locator(".cin").inputValue(), "");
  assert.equal(await p.locator(".ubub__text").first().innerText(), "line one\nline two");
  const prompt = await sim(p, () => window.__zmc.sim.prompts[0].text);
  assert.match(prompt, /<zotero-context>[\s\S]*Bertrand and Mullainathan 2004[\s\S]*<\/zotero-context>\n\nline one\nline two/);
});

await test("message content remains selectable when Zotero's host disables text selection", async (p) => {
  await p.evaluate(() => { window.__zmc.shadow.host.style.userSelect = "none"; });
  await send(p, "compare");
  await done(p);
  const selectable = await p.evaluate(() => {
    const root = window.__zmc.shadow;
    const selectors = [".md", ".ubub__text", ".thought__body", ".sd__pre", ".plan__t", ".perm__what", ".notice__body", ".stopnote"];
    return Object.fromEntries(selectors.map((selector) => {
      const el = root.querySelector(selector);
      return [selector, el ? getComputedStyle(el).userSelect : null];
    }));
  });
  assert.equal(selectable[".md"], "text", "assistant prose overrides the host's non-selectable chrome");
  assert.equal(selectable[".ubub__text"], "text", "the user's message is selectable too");
});

await test("escape stops a running answer; the stopped turn says so", async (p) => {
  await sim(p, () => { window.__zmc.sim.speed = 20; });
  await send(p, "slow answer");
  await p.waitForSelector(".md--streaming");
  await p.locator(".cin").press("Escape");
  await done(p, "cancelled");
  assert.match(await p.locator(".stopnote").innerText(), /Stopped/);
  assert.equal(await p.locator(".send--stop").count(), 0);
});

await test("citation chips open the page; sources list each item once", async (p) => {
  await send(p, "compare");
  await done(p);
  assert.equal(await p.locator(".cite").count(), 4);
  await p.locator(".cite").nth(1).click();
  const opened = await sim(p, () => window.__zmc.sim.opened);
  assert.deepEqual(opened, ["zotero://open-pdf/library/items/PAGER009?page=9"]);
  await p.locator(".foot__src").click();
  assert.equal(await p.locator(".source").count(), 3);
  assert.match(await p.locator(".source").nth(1).innerText(), /Pager et al\. 2009\s*pp\. 9, 12/);
  // a link with &quote=: the chip's label stays "Author year, p.N", the tooltip shows the quote, a click passes it on
  const quoted = p.locator(".cite").first();
  assert.equal(await quoted.innerText(), "Bertrand and Mullainathan 2004, p.8");
  assert.equal(await quoted.getAttribute("title"), "“applicants with White names receive 50 percent more callbacks for interviews”");
  await quoted.click();
  assert.match((await sim(p, () => window.__zmc.sim.opened)).at(-1), /^zotero:\/\/open-pdf\/library\/items\/BM2004AB\?page=8&quote=applicants%20with%20White/);
  await p.locator(".source").first().click();
  assert.equal((await sim(p, () => window.__zmc.sim.opened)).at(-1), "zotero://open-pdf/library/items/BM2004AB?page=8", "the sources fold opens the page");
  await p.locator("a", { hasText: "the OSF page" }).click();
  assert.equal((await sim(p, () => window.__zmc.sim.opened)).at(-1), "https://osf.io/example", "http links go through host.open, the window never navigates");
});

await test("@ search adds a chip and removes the @text; keyboard only", async (p) => {
  await p.locator(".cin").click();
  await p.keyboard.type("see @lund");
  // Shorter queries can already include Lundberg while the final search is debounced.
  await p.waitForSelector('.pop__i:only-child:has-text("Lundberg")');
  assert.equal(await p.locator(".pop__i").count(), 1);
  await p.keyboard.press("Enter");
  await p.waitForSelector(".cchips .chip:not(.chip--auto)");
  assert.equal(await p.locator(".cin").inputValue(), "see ");
  assert.equal(await p.locator(".pop").isVisible(), false);
  assert.match(await p.locator(".cchips .chip:not(.chip--auto)").innerText(), /Lundberg 2021/);
  await p.locator(".cchips .chip:not(.chip--auto) .chip__x").click();
  assert.equal(await p.locator(".cchips .chip:not(.chip--auto)").count(), 0);
});

await test("escape closes the @ popup without stopping or sending", async (p) => {
  await p.locator(".cin").click();
  await p.keyboard.type("@pa");
  await p.waitForSelector(".pop__i");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".pop").isVisible(), false);
  assert.equal(await p.locator(".cin").inputValue(), "@pa");
});

await test("a failing search shows the error inside the popup", async (p) => {
  await sim(p, () => { window.__zmc.sim.searchFails = true; });
  await p.locator('button[aria-label="Add a source"]').click();
  await p.waitForSelector(".pop__status--bad");
  assert.match(await p.locator(".pop__status").innerText(), /local API/);
});

await test("pinning keeps a chip when the focus moves; dismissing hides it until it returns", async (p) => {
  await p.locator(".chip__pin").click();
  await sim(p, () => window.__zmc.sim.setContext("none"));
  assert.match(await p.locator(".cchips").innerText(), /Bertrand/);
  await p.locator(".chip__pin").click(); // unpin
  assert.equal(await p.locator(".cchips .chip").count(), 0);
  await sim(p, () => window.__zmc.sim.setContext("item"));
  await p.locator(".chip").hover();
  await p.locator(".chip__x").click();
  assert.equal(await p.locator(".cchips .chip").count(), 0);
  await sim(p, () => window.__zmc.sim.setContext("none"));
  await sim(p, () => window.__zmc.sim.setContext("item"));
  assert.equal(await p.locator(".cchips .chip").count(), 1, "back in focus: shown again");
});

await test("selected area tile: thumbnail, click goes to the annotation, × on hover removes it", async (p) => {
  await sim(p, () => window.__zmc.sim.setContext("area"));
  assert.ok(await p.locator(".thumb__img").isVisible());
  const box = await p.locator(".thumb").boundingBox();
  assert.deepEqual([box.width, box.height], [72, 72], "a small tile, not a full-width card");
  assert.equal(await p.locator(".thumb__x").isVisible(), false, "× only on hover");
  await p.getByRole("button", { name: /^Preview Selected Area/ }).click();
  await p.waitForSelector(".lb .lb__img");
  assert.ok(await p.locator(".lb__x").evaluate((b) => b === b.getRootNode().activeElement), "focus moves to Close");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".lb").count(), 0, "Esc closes the preview");
  await p.getByRole("button", { name: /^Preview Selected Area/ }).click();
  await p.locator(".lb").click({ position: { x: 5, y: 5 } });
  assert.equal(await p.locator(".lb").count(), 0, "a click outside the picture closes it");
  assert.equal(await p.locator(".thumb__x").isVisible(), false, "closing with the mouse leaves no × up on the tile");
  await p.getByRole("button", { name: /^Preview Selected Area/ }).click();
  await p.getByRole("button", { name: "Go to Annotation" }).click();
  assert.equal(await p.locator(".lb").count(), 0);
  assert.equal((await sim(p, () => window.__zmc.sim.opened)).at(-1).annotationKey, "ANNAREA1");
  await send(p, "explain");
  await done(p);
  const images = await sim(p, () => window.__zmc.sim.prompts[0].images?.length);
  assert.equal(images, 1, "the area image goes with the question");
  assert.equal(await p.locator(".thumb").count(), 0, "sent, it leaves the composer while it stays selected");
});

await test("a tile's x shows on hover and removes it before sending", async (p) => {
  await sim(p, () => window.__zmc.sim.setContext("area"));
  await p.locator(".thumb").hover();
  await p.locator(".thumb__x").click();
  assert.equal(await p.locator(".thumb").count(), 0);
});

await test("an unchanged area and selection go once; later turns only name them", async (p) => {
  await sim(p, () => window.__zmc.sim.setContext("area"));
  for (const q of ["first", "second"]) { await send(p, q); await done(p); await p.waitForFunction((k) => window.__zmc.sim.prompts.length === k, q === "first" ? 1 : 2); }
  const [a, b] = await sim(p, () => window.__zmc.sim.prompts.map((x) => ({ text: x.text, images: x.images?.length ?? 0 })));
  assert.equal(a.images, 1);
  assert.equal(b.images, 0, "the same picture is not sent twice");
  assert.match(b.text, /Still pointing at, unchanged[^\n]*selected area p\.19 \(annotation ANNAREA1\)/);
});

await test("context meter: hidden without numbers, a ring whenever the backend says, amber at 70%, red and a new-chat nudge at 85%", async (p) => {
  const turn = async (q, k) => { await send(p, q); await p.waitForFunction((n) => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === n, k); };
  const level = () => p.locator(".cmeter").getAttribute("data-level");
  await turn("hello", 1);
  assert.equal(await p.locator(".cmeter").isVisible(), false, "the backend reported nothing: no meter");
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 30000, size: 200000 }; });
  await turn("again", 2);
  assert.ok(await p.locator(".cmeter").isVisible(), "15%: the ring shows, quietly");
  assert.equal(await level(), "");
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 124000, size: 200000 }; });
  await turn("more", 3);
  assert.equal(await p.locator(".cmeter").getAttribute("title"), null, "no native tooltip: ours shows at once (the next test)");
  assert.equal(await p.locator(".cmeter").getAttribute("aria-label"), "Context: 62% full (124k of 200k tokens). Show details");
  assert.equal(await p.locator(".cmeter__arc").getAttribute("stroke-dasharray"), "62 100");
  assert.equal(await level(), "");
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 150000, size: 200000 }; });
  await turn("warmer", 4);
  assert.equal(await level(), "warm");
  assert.equal(await p.locator(".cnote").isVisible(), false);
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 176000, size: 1000000 }; });
  await turn("a bigger window", 5);
  assert.match(await p.locator(".cmeter").getAttribute("aria-label"), /^Context: 18% full \(176k of 1M tokens\)/);
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 176000, size: 200000 }; });
  await turn("even more", 6);
  assert.equal(await level(), "full");
  assert.ok(await p.locator(".cnote").isVisible(), "88%: the suggestion shows");
  await p.locator(".cnote").getByRole("button", { name: "Dismiss" }).click();
  assert.equal(await p.locator(".cnote").isVisible(), false, "dismissed");
  await p.locator(".cnote").evaluate((e) => { e.hidden = false; }); // bring it back to test its button
  await p.locator(".cnote").getByRole("button", { name: "New chat" }).click();
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".msg--assistant"));
  assert.equal(await p.locator(".cmeter").isVisible(), false, "a new chat starts empty");
  assert.equal(await p.locator(".cnote").isVisible(), false);
});

const ringAt = async (p, used, size = 200000, q = "hello") => {
  await sim(p, (u) => { window.__zmc.sim.contextUsage = u; }, { used, size });
  const k = await p.locator('.msg--assistant[data-state="end_turn"]').count();
  await send(p, q);
  await p.waitForFunction((n) => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === n, k + 1);
};
const tipText = (p) => p.locator(".ctip").evaluate((e) => [...e.children].map((c) => c.textContent).join(" | "));

await test("context ring: hover or keyboard focus shows the number at once; leaving, blur and Esc hide it", async (p) => {
  await ringAt(p, 124000);
  const ring = p.locator(".cmeter"), tip = p.locator(".ctip");
  assert.equal(await tip.isVisible(), false);
  await ring.hover();
  assert.ok(await tip.isVisible(), "shown on hover, no delay");
  assert.equal(await tipText(p), "62% of context used | 124k of 200k tokens");
  const g = await p.evaluate(() => { const r = (s) => window.__zmc.shadow.querySelector(s).getBoundingClientRect(); const t = r(".ctip"), m = r(".cmeter"), c = r(".composer"); return { above: t.bottom <= m.top, inside: t.left >= c.left && t.right <= c.right, centred: Math.abs((t.left + t.right) / 2 - (m.left + m.right) / 2) < 2 || t.right >= c.right - 6 }; });
  assert.deepEqual(g, { above: true, inside: true, centred: true });
  assert.equal(await p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelector(".cmeter")).cursor), "pointer");
  await p.mouse.move(2, 2);
  assert.equal(await tip.isVisible(), false, "leaving hides it");
  // Keyboard focus (WebKit on macOS does not Tab to buttons, so the focus moves from the message box as Tab would).
  const focus = (sel) => p.evaluate((sel) => { const s = window.__zmc.shadow; s.querySelector(".cin").focus(); s.querySelector(sel).focus(); }, sel);
  await focus(".cmeter");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.className), "cmeter");
  assert.ok(await tip.isVisible(), "keyboard focus shows it");
  await p.keyboard.press("Escape");
  assert.equal(await tip.isVisible(), false, "Esc hides it");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.className), "cmeter", "and keeps the focus");
  await focus(".cmeter");
  assert.ok(await tip.isVisible());
  await focus(".cin");
  assert.equal(await tip.isVisible(), false, "blur hides it");
});

await test("context ring: a click opens the popover with this chat's real numbers; Esc and an outside press close it", async (p) => {
  await ringAt(p, 124000);
  const ring = p.locator(".cmeter"), pop = p.locator(".cpop");
  await ring.hover();
  await ring.click();
  await pop.waitFor();
  assert.equal(await p.locator(".ctip").isVisible(), false, "the tooltip gives way to the popover");
  assert.equal(await ring.getAttribute("aria-expanded"), "true");
  assert.equal(await pop.getAttribute("role"), "dialog");
  assert.equal(await p.locator(".cpop__title").innerText(), "Context window");
  assert.equal(await p.locator(".cpop__pct").innerText(), "62%");
  assert.equal(await p.locator(".cpop__fill").evaluate((e) => e.style.width), "62%");
  assert.equal(await p.locator(".cpop__tok").innerText(), "124k of 200k tokens");
  assert.match(await p.locator(".cpop__why").innerText(), /^Everything the agent holds in mind in this chat/);
  const facts = () => p.locator(".cpop__facts").evaluate((e) => [...e.children].map((c) => c.textContent));
  const f = await facts();
  assert.deepEqual(f.slice(0, 4), ["Messages", "2", "Last turn", "13k in · 912 out"]);
  assert.ok(!f.includes("Cost"), "cost only with Show tokens and cost on");
  assert.ok(!f.includes("Summarised"), "no compaction yet: no row");
  assert.equal(f[4], "Sent with your last message");
  assert.match(f[5], /^Reader p\.997.* in full$/);
  const acts = await pop.locator("button").evaluateAll((bs) => bs.map((b) => [b.textContent, b.classList.contains("btn--solid")]));
  assert.deepEqual(acts, [["Summarise now", false], ["New chat", false]], "under 70%: New chat is not the main action");
  await p.keyboard.press("Escape");
  assert.equal(await pop.count(), 0, "Esc closes");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.className), "cmeter", "the focus goes back to the ring");
  await p.keyboard.press("Enter");
  await pop.waitFor();
  assert.ok(await p.evaluate(() => window.__zmc.shadow.querySelector(".cpop").contains(window.__zmc.shadow.activeElement)), "Enter opens it, focus inside");
  await p.locator(".feed").click({ position: { x: 8, y: 8 } });
  assert.equal(await pop.count(), 0, "an outside press closes");
  await ring.click();
  await p.locator(".pick--mode").click();
  assert.equal(await pop.count(), 0, "another menu replaces it");
  await p.keyboard.press("Escape");
  await sim(p, () => window.__zmc.host.setSettings({ showUsage: true }));
  await ringAt(p, 150000, 200000, "more");
  await ring.click();
  assert.equal(await pop.getAttribute("data-level"), "warm");
  assert.deepEqual((await facts()).slice(0, 6), ["Messages", "4", "Last turn", "13k in · 912 out", "Cost", "$0.031 last turn"]);
  assert.equal(await pop.locator('[data-act="new"]').evaluate((b) => b.classList.contains("btn--solid")), true, "from 70%: New chat is the main action");
  await pop.locator('[data-act="new"]').click();
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".msg--assistant"));
  assert.equal(await pop.count(), 0);
  assert.equal(await ring.isVisible(), false, "a new chat has no fill to show");
});

await test("context ring: Summarise now runs the agent's /compact; no turn appears, the ring drops and the popover counts it", async (p) => {
  await ringAt(p, 176000);
  assert.equal(await p.locator(".cmeter").getAttribute("data-level"), "full");
  await p.locator(".cmeter").click();
  await p.locator('.cpop [data-act="compact"]').click();
  assert.equal(await p.locator(".cpop").count(), 0);
  await p.waitForSelector(".notice", { timeout: 4000 });
  assert.match(await p.locator(".notice").innerText(), /summarised to make room/);
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".cmeter").dataset.level === "");
  assert.equal(await p.locator(".cmeter").getAttribute("aria-label"), "Context: 3% full (6k of 200k tokens). Show details");
  assert.equal(await p.locator(".msg--assistant").count(), 1, "the compaction is not an answer");
  assert.equal(await p.locator(".cnote").isVisible(), false, "the long-chat nudge goes with the fill");
  await p.locator(".cmeter").click();
  const f = await p.locator(".cpop__facts").evaluate((e) => [...e.children].map((c) => c.textContent));
  assert.deepEqual(f.slice(0, 2), ["Messages", "2"]);
  assert.equal(f[f.indexOf("Summarised") + 1], "once");
});

await test("context ring at 300px: the tooltip and the popover fit inside the composer, nothing scrolls sideways", async (p) => {
  await sim(p, () => window.__zmc.host.setSettings({ showUsage: true }));
  await ringAt(p, 176000);
  await p.locator(".cmeter").hover();
  const r = (s) => p.evaluate((s) => { const b = window.__zmc.shadow.querySelector(s).getBoundingClientRect(); return { l: b.left, r: b.right, t: b.top, b: b.bottom }; }, s);
  const c = await r(".composer"), t = await r(".ctip"), m = await r(".cmeter");
  assert.ok(t.l >= c.l && t.r <= c.r && t.b <= m.t, JSON.stringify({ c, t, m }));
  await p.locator(".cmeter").click();
  await p.locator(".cpop").waitFor();
  const q = await r(".cpop");
  assert.ok(q.l >= c.l - 1 && q.r <= c.r + 1 && q.b <= m.t && q.t >= 0, JSON.stringify({ c, q }));
  const over = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".cpop, .cpop *")].filter((e) => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).overflowX !== "visible").map((e) => e.className));
  assert.deepEqual(over, []);
  assert.equal(await p.evaluate(() => document.scrollingElement.scrollWidth <= window.innerWidth), true);
}, { width: 300 });

await test("permission: answering resolves the card and the saved log replays the same", async (p) => {
  await sim(p, () => { window.__zmc.sim.speed = 5; });
  await send(p, "add a note");
  await p.waitForSelector(".perm__opts");
  await p.getByRole("button", { name: "Always allow" }).click();
  await done(p);
  assert.match(await p.locator(".perm--done").innerText(), /Always allow/);
  const saved = await sim(p, () => window.__zmc.sim.writes.filter((w) => w.ev.t === "permission").map((w) => w.ev.resolved));
  assert.deepEqual(saved, [undefined, "always"]);
});

await test("saving merges text deltas: far fewer writes than events", async (p) => {
  await send(p, "compare");
  await done(p);
  await p.waitForTimeout(800);
  const w = await sim(p, () => window.__zmc.sim.writes.map((x) => x.ev.t));
  assert.ok(w.filter((t) => t === "text").length <= 3, `text writes: ${w.filter((t) => t === "text").length}`);
  assert.ok(w.includes("user") && w.includes("turn_end"));
});

await test("history: two active prompts survive switching, approval stays in the original chat", async (p) => {
  const plus = () => p.getByRole("button", { name: "New chat", exact: true }).click();
  const history = () => p.getByRole("button", { name: "History", exact: true }).click();
  const row = (text) => p.locator(".hist__all .hrow").filter({ hasText: text });
  await send(p, "permission A");
  await p.waitForSelector(".perm__opts");
  await p.locator(".cin").fill("draft A");
  await plus();
  assert.equal(await p.locator(".cin").inputValue(), "");
  await send(p, "permission B");
  await p.waitForSelector(".perm__opts");
  await history();
  assert.equal(await row("permission A").locator(".hrow__del").isDisabled(), true);
  assert.match(await row("permission B").locator(".hrow__m").innerText(), /Waiting for approval/);
  await row("permission A").locator(".hrow__main").click();
  assert.equal(await p.locator(".cin").inputValue(), "draft A");
  await p.getByRole("button", { name: "Deny", exact: true }).click();
  await done(p);
  assert.match(await p.locator(".perm--done").innerText(), /Deny/);
  await history();
  await row("permission B").locator(".hrow__main").click();
  await p.locator(".send--stop").click();
  await done(p, "cancelled");
  await history();
  await row("permission A").locator(".hrow__main").click();
  await done(p);
  assert.equal(await p.locator(".ubub__text").innerText(), "permission A");
  assert.equal(await sim(p, () => window.__zmc.sim.prompts.length), 2);
}, { params: { ctx: "none", nohistory: 1 } });

await test("history: resume, continue, delete; new chat clears", async (p) => {
  await p.locator('button[aria-label="History"]').click();
  await p.waitForSelector(".hrow__main");
  await p.locator(".hrow__main").first().click();
  await p.waitForSelector(".msg--assistant");
  assert.match(await p.locator(".ubub__text").first().innerText(), /Compare callback ratios/);
  await send(p, "and again");
  await done(p);
  assert.equal(await p.locator(".msg--user").count(), 2);
  await p.locator('button[aria-label="History"]').click();
  await p.locator(".hrow__del").first().click();
  await p.getByRole("button", { name: "Delete", exact: true }).click();
  await p.locator('button[aria-label="New chat"]').click();
  assert.equal(await p.locator(".msg").count(), 0);
  assert.ok(await p.locator(".empty").isVisible());
});

const ended = (p, n) => p.waitForFunction((k) => window.__zmc.shadow.querySelectorAll(`.msg--assistant[data-state="end_turn"]`).length >= k, n, { timeout: 8000 });

await test("chat title: the paper names the chat; the header edit saves on Enter, cancels on Esc, blank does nothing", async (p) => {
  await sim(p, () => window.__zmc.sim.setSettingsElsewhere({ titleSource: "paper" }));
  await send(p, "what is the callback gap?"); // the default context is the open reader: the paper's title names the chat
  await ended(p, 1);
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hd__title")?.textContent.includes("Are Emily and Greg"));
  assert.ok(!(await p.locator(".hd__title").getAttribute("hidden")));
  await p.locator(".hd__title").click();
  await p.locator(".hd__title-input").fill("a name I typed");
  await p.locator(".hd__title-input").press("Escape");
  assert.match(await p.locator(".hd__title").innerText(), /Are Emily and Greg/, "Esc keeps the name");
  await p.locator(".hd__title").click();
  await p.locator(".hd__title-input").fill("   ");
  await p.locator(".hd__title-input").press("Enter");
  assert.match(await p.locator(".hd__title").innerText(), /Are Emily and Greg/, "a blank rename changes nothing");
  await p.locator(".hd__title").click();
  await p.locator(".hd__title-input").fill("My own name");
  await p.locator(".hd__title-input").press("Enter");
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hd__title")?.textContent === "My own name");
  await send(p, "retitle this please"); // the agent names the session mid-turn
  await ended(p, 2);
  assert.equal(await p.locator(".hd__title").innerText(), "My own name", "a user rename is final: the agent's title no longer wins");
  const locked = await sim(p, async () => (await window.__zmc.host.sessions()).find((s) => s.title === "My own name")?.titleLocked);
  assert.equal(locked, true, "the store carries the lock");
});

await test("chat title: the agent's own summary replaces the paper name while the chat is untouched", async (p) => {
  await send(p, "retitle: summarize the discussion");
  await ended(p, 1);
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hd__title")?.textContent === "The audit-study question, summarised by the agent");
  await p.locator('button[aria-label="History"]').click();
  assert.match(await p.locator(".hrow__t").first().innerText(), /summarised by the agent/, "the history row carries the agent's name");
});

await test("history: rename from a row; the row, the store and the open chat's header follow", async (p) => {
  await send(p, "hello there");
  await ended(p, 1);
  await p.locator('button[aria-label="History"]').click();
  await p.locator(".hrow__ren").first().hover();
  await p.locator(".hrow__ren").first().click();
  await p.locator(".hrow__edit").fill("A clearer name");
  await p.locator(".hrow__edit").press("Enter");
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hrow__t")?.textContent === "A clearer name");
  const stored = await sim(p, async () => { const s = (await window.__zmc.host.sessions()).sort((a, b) => b.updatedAt - a.updatedAt)[0]; return [s.title, s.titleLocked]; });
  assert.deepEqual(stored, ["A clearer name", true]);
  await p.keyboard.press("Escape"); // back to the chat, which is the one just renamed
  assert.equal(await p.locator(".hd__title").innerText(), "A clearer name", "the open chat's header follows a rename done in the list");
});

await test("chat title: Enter or Esc during IME composition neither saves nor cancels the rename (header and history row)", async (p) => {
  await send(p, "hello there");
  await ended(p, 1);
  await p.locator(".hd__title").click();
  await p.locator(".hd__title-input").fill("zhongwen");
  await p.locator(".hd__title-input").dispatchEvent("keydown", { key: "Enter", isComposing: true, bubbles: true });
  await p.locator(".hd__title-input").dispatchEvent("keydown", { key: "Escape", isComposing: true, bubbles: true });
  assert.equal(await p.locator(".hd__title-input").count(), 1, "the edit is still open: that Enter picked a candidate");
  await p.locator(".hd__title-input").press("Enter");
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hd__title")?.textContent === "zhongwen");
  await p.locator('button[aria-label="History"]').click();
  await p.locator(".hrow__ren").first().click();
  await p.locator(".hrow__edit").fill("nihongo");
  await p.locator(".hrow__edit").dispatchEvent("keydown", { key: "Enter", isComposing: true, bubbles: true });
  assert.equal(await p.locator(".hrow__edit").count(), 1, "the row edit is still open too");
  await p.locator(".hrow__edit").press("Enter");
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hrow__t")?.textContent === "nihongo");
});

await test("history: renaming another chat's row leaves the open chat's header alone", async (p) => {
  // The default names a chat after the open paper; name by the question so each chat has its own row text.
  await p.locator('button[aria-label="Settings"]').click();
  await p.locator('select[aria-label="Name new chats by"]').selectOption("question");
  await p.waitForFunction(() => window.__zmc.host.getSettings().titleSource === "question");
  await p.keyboard.press("Escape");
  await send(p, "the first chat");
  await ended(p, 1);
  await p.locator('button[aria-label="New chat"]').click();
  await send(p, "the second chat");
  await ended(p, 1);
  await p.locator('button[aria-label="History"]').click();
  const row = p.locator(".hist__all .hrow", { hasText: "the first chat" });
  await row.locator(".hrow__ren").click();
  await p.locator(".hrow__edit").fill("Renamed first");
  await p.locator(".hrow__edit").press("Enter");
  await p.waitForFunction(() => [...window.__zmc.shadow.querySelectorAll(".hrow__t")].some((e) => e.textContent === "Renamed first"));
  await p.keyboard.press("Escape");
  assert.match(await p.locator(".hd__title").innerText(), /the second chat/, "the open chat keeps its own name");
  const lockedOpen = await sim(p, async () => (await window.__zmc.host.sessions()).filter((s) => s.titleLocked).map((s) => s.title));
  assert.deepEqual(lockedOpen, ["Renamed first"], "only the renamed row is locked");
});

await test("settings: the title-source dropdown names the next chat", async (p) => {
  await p.locator('button[aria-label="Settings"]').click();
  await p.locator('select[aria-label="Name new chats by"]').selectOption("question");
  await p.waitForFunction(() => window.__zmc.host.getSettings().titleSource === "question");
  await p.keyboard.press("Escape");
  await p.locator('button[aria-label="New chat"]').click();
  await send(p, "a question with a paper in focus"); // the reader chip is attached, but the source says: the question
  await ended(p, 1);
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hd__title")?.textContent === "a question with a paper in focus");
});

const atBottomSel = "(() => { const s = window.__zmc.shadow.querySelector('.feed'); return s.scrollHeight - s.clientHeight - s.scrollTop < 4; })()";
const topOf = "window.__zmc.shadow.querySelector('.feed').scrollTop";

await test("scroll on send: the default jumps to the newest message; off holds a scrolled-up reader's place", async (p) => {
  await send(p, "long");
  await ended(p, 1);
  const scrollable = await p.evaluate(() => { const s = window.__zmc.shadow.querySelector(".feed"); return s.scrollHeight > s.clientHeight + 100; });
  assert.ok(scrollable, "the long answer makes the feed scrollable");
  // a reader going back over the text: the scroller takes keys (Home is one of follow.ts's up intents);
  // the feed scrolls smoothly, so wait for the position to settle rather than a fixed delay
  const toTop = async () => { await p.locator(".feed").focus(); await p.keyboard.press("Home"); await p.waitForFunction("window.__zmc.shadow.querySelector('.feed').scrollTop === 0", null, { timeout: 3000 }); };
  await toTop();
  assert.equal(await p.evaluate(topOf), 0, "scrolled up");
  // default (on): sending jumps back to the newest message
  await send(p, "another");
  await ended(p, 2);
  await p.waitForFunction(atBottomSel, null, { timeout: 3000 }).catch(() => {});
  assert.ok(await p.evaluate(atBottomSel), "at the newest message after send (default)");
  // off: sending while scrolled up holds the position through the turn and its answer
  await toTop();
  await sim(p, () => window.__zmc.sim.setSettingsElsewhere({ scrollOnSend: false }));
  await send(p, "one from up here");
  await ended(p, 3);
  assert.ok((await p.evaluate(topOf)) < 100, `the feed holds the reader's place while the answer streams (top=${await p.evaluate(topOf)})`);
  // the jump pill is the way back down
  await p.locator(".jump").click();
  await p.waitForFunction(atBottomSel, null, { timeout: 3000 });
});

await test("settings: api key saved, removed; prompts edited and shortcut runs it", async (p) => {
  await p.locator('button[aria-label="Settings"]').click();
  await p.getByRole("radio", { name: "API key" }).click();
  await p.locator('input[type="password"]').fill("sk-test-123");
  await p.getByRole("button", { name: "Save", exact: true }).click();
  await p.waitForSelector(".keyrow__ok");
  assert.equal(await sim(p, () => window.__zmc.sim.keys["claude-code"]), "sk-test-123");
  assert.match(await p.locator(".stat__t").innerText(), /API key/);
  await p.getByRole("button", { name: "Remove" }).click();
  await p.waitForFunction(() => !window.__zmc.sim.keys["claude-code"]);
  await p.locator('button[aria-label="Edit Detailed summary"]').click();
  await p.locator('input[aria-label="Prompt title"]').fill("Brief summary");
  await p.locator('input[aria-label="Prompt title"]').press("Tab");
  await p.waitForFunction(() => window.__zmc.host.getSettings().prompts[0].title === "Brief summary");
  assert.equal(await sim(p, () => window.__zmc.host.getSettings().prompts[0].slot), 1, "editing keeps the pin");
  await p.keyboard.press("Escape");
  await sim(p, () => window.__zmc.panel.runPrompt(2));
  await done(p);
  assert.match(await p.locator(".ubub__text").first().innerText(), /five sentences/);
});

await test("status: fix streams its output, then the check passes", async (p) => {
  await p.locator(".stat").click();
  await p.getByRole("button", { name: "Install zotero-cli" }).click();
  await p.waitForFunction(() => [...window.__zmc.shadow.querySelectorAll(".check .fixlog")].some((l) => !l.hidden && l.textContent.includes("Installed 1 executable")));
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".status__sum")?.textContent.includes("Everything is set up"));
}, { params: { doctor: "cli", speed: 10 } });

await test("zotero API down: designed card with restart guidance, chat still allowed", async (p) => {
  const card = p.locator(".setup");
  await card.waitFor();
  assert.match(await card.innerText(), /Restart Zotero/);
  assert.equal(await p.locator(".send").isDisabled(), true);
  await p.locator(".cin").fill("hi");
  assert.equal(await p.locator(".send").isDisabled(), false);
}, { params: { doctor: "zotero-api" } });

await test("no backend: Send is blocked and says why", async (p) => {
  await p.locator(".setup").waitFor();
  await p.locator(".cin").fill("hi");
  assert.equal(await p.locator(".send").isDisabled(), true);
  assert.match(await p.locator(".setup").innerText(), /not logged in/);
}, { params: { doctor: "backend" } });

await test("a dead bridge shows an error notice with a fix route, then a retry starts a fresh one", async (p) => {
  await sim(p, () => { window.__zmc.sim.startFails = "prompt"; });
  await send(p, "hello");
  await p.waitForSelector(".notice--error");
  await p.getByRole("button", { name: "Check setup" }).click();
  assert.ok(await p.locator(".status__top").isVisible());
  await p.keyboard.press("Escape");
  await send(p, "hello again");
  await done(p);
}, {});

await test("mode and model pickers apply and persist", async (p) => {
  await p.locator(".pick--mode").click();
  await p.getByRole("menuitemradio", { name: /Plan/ }).click();
  await p.waitForFunction(() => /Plan/.test(window.__zmc.shadow.querySelector(".pick--mode").textContent));
  assert.equal(await sim(p, () => window.__zmc.host.getSettings().mode["claude-code"]), "plan");
  await p.locator(".pick--model").click();
  await p.getByRole("menuitemradio", { name: /Haiku/ }).click();
  await p.waitForFunction(() => /Haiku/.test(window.__zmc.shadow.querySelector(".pick--model").textContent));
});

const openSettings = async (p) => { await p.locator('button[aria-label="Settings"]').click(); await p.waitForSelector('section[aria-label="Agent"] .field'); };
const toggle = (p, label) => p.getByRole("switch", { name: label }).click();
const settings = (p) => p.evaluate(() => JSON.parse(JSON.stringify(window.__zmc.host.getSettings())));

await test("settings: switches save at once; Enter-to-send changes the composer's keys", async (p) => {
  await openSettings(p);
  await toggle(p, /Follow what I'm reading/);
  assert.equal((await settings(p)).followFocus, false);
  await toggle(p, /Press Enter to send/);
  assert.equal((await settings(p)).enterToSend, false);
  await p.getByRole("button", { name: "Back to the chat" }).click();
  await p.locator(".cin").fill("first");
  await p.locator(".cin").press("Enter");
  assert.equal(await p.locator(".msg").count(), 0, "Enter no longer sends");
  assert.equal(await p.locator(".cin").inputValue(), "first\n");
  assert.match(await p.locator(".send").getAttribute("title"), /Enter/);
  await p.keyboard.type("second");
  await p.locator(".cin").press("Control+Enter");
  await done(p);
  assert.equal(await p.locator(".ubub__text").first().innerText(), "first\nsecond");
});

await test("a tool step reads as what it does; the raw command stays in the tooltip", async (p) => {
  await send(p, "compare");
  await done(p);
  const title = p.locator(".step__title").first();
  assert.equal(await title.innerText(), "Search library for “hiring discrimination audit”");
  assert.equal(await title.getAttribute("title"), 'cd /Users/you/Documents && zotero-cli --json search "hiring discrimination audit" --limit 10');
});

await test("settings: hiding the thinking and expanding tool steps apply to what is already shown", async (p) => {
  await send(p, "compare");
  await done(p);
  assert.equal(await p.locator(".thought").count(), 1);
  assert.equal(await p.locator(".step--open").count(), 0);
  await openSettings(p);
  await toggle(p, /Show the agent's thinking/);
  await toggle(p, /Expand tool steps/);
  await p.getByRole("button", { name: "Back to the chat" }).click();
  assert.equal(await p.locator(".thought").count(), 0);
  assert.equal(await p.locator(".step--open").count(), 2);
  await p.locator(".step__detail").first().scrollIntoViewIfNeeded();
  assert.ok(await p.locator(".step__detail .sd__pre").first().isVisible());
  await p.locator(".step__row").first().click();
  assert.equal(await p.locator(".step--open").count(), 1, "a step the user closes stays closed");
});

await test("pickers: effort, model and mode act on the live session and save into that backend only", async (p) => {
  await p.locator(".cin").click();
  await p.waitForFunction(() => window.__zmc.sim.closed === 0 && /Sonnet/.test(window.__zmc.shadow.querySelector(".pick--model").textContent));
  await p.locator(".pick--model").click();
  await p.locator('.mdd .eff__stop[title="High"]').click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().effort["claude-code"] === "high");
  assert.match(await p.locator(".pick--model .pick__e").innerText(), /High/);
  assert.equal(await p.locator(".eff__cur").innerText(), "High");
  assert.equal(await p.locator(".eff__rec").count(), 0, "Recommended marks only the agent's default level");
  // dragging along the track moves through the levels and applies the one it is released on
  const t = await p.locator(".eff__track").boundingBox();
  await p.mouse.move(t.x + t.width - 14, t.y + t.height / 2); await p.mouse.down();
  await p.mouse.move(t.x + 14, t.y + t.height / 2, { steps: 8 }); await p.mouse.up();
  await p.waitForFunction(() => window.__zmc.host.getSettings().effort["claude-code"] === "low");
  // the keys: arrows step, Enter applies and closes
  await p.locator(".eff__track").focus();
  await p.keyboard.press("ArrowRight"); await p.keyboard.press("ArrowRight");
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => window.__zmc.host.getSettings().effort["claude-code"] === "high");
  assert.equal(await p.locator(".mdd").count(), 0, "Enter on the slider applies and closes");
  await p.locator(".pick--mode").click();
  await p.getByRole("menuitemradio", { name: /Plan/ }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().mode["claude-code"] === "plan");
  const s = await settings(p);
  assert.deepEqual([s.effort.codex, s.effort.pi, s.mode.codex, s.model["claude-code"]], ["", "", "", ""]);
  await openSettings(p);
  await p.locator(".seg__opt", { hasText: /^pi$/ }).first().click();
  // pi's own card once its options are known (kept from an earlier session, so at once): no permission radios; the fields
  // are its model and effort, the title-source dropdown, the translate target and the translator's model. (This used to
  // wait for 3 fields, which was the page while the catalog was still being read.)
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".radio").length === 0 && window.__zmc.shadow.querySelectorAll(".field").length === 5);
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".pick--mode").isVisible(), false, "pi has no permission modes");
  assert.match(await p.locator(".pick--model .pick__e").innerText(), /Off/, "pi's own effort default");
});

await test("languages: Zotero in Chinese draws the panel in Chinese; the Interface language setting redraws it at once, chat and draft kept", async (p) => {
  const english = /^[\x20-\x7e…]+$/;
  assert.equal(await p.locator('button[aria-label="设置"]').count(), 1, "Zotero's own word for Settings");
  assert.doesNotMatch(await p.locator(".cin").getAttribute("placeholder"), english);
  assert.doesNotMatch(await p.locator(".empty h2").innerText(), english);
  await send(p, "hello");
  await done(p);
  await p.locator(".cin").fill("a draft");
  await p.locator('button[aria-label="设置"]').click();
  await p.waitForSelector("#look select");
  for (const title of await p.locator(".sec__t").allInnerTexts()) assert.doesNotMatch(title, english, `card “${title}”`);
  assert.match(await p.locator("#look select option").first().innerText(), /简体中文/, "Automatic names Zotero's language");
  await p.locator("#look select").selectOption("en");
  await p.waitForSelector('button[aria-label="Settings"]');
  assert.equal(await settings(p).then((s) => s.uiLanguage), "en");
  assert.equal(await p.locator(".sec__t", { hasText: "Appearance" }).count(), 1, "the settings screen stays open, now in English");
  await p.getByRole("button", { name: "Back to the chat" }).click();
  assert.equal(await p.locator(".msg--user").count(), 1, "the chat is still there");
  assert.equal(await p.locator(".cin").inputValue(), "a draft");
  assert.equal(await p.locator(".cin").getAttribute("placeholder"), "Ask about your library…");
}, { params: { lang: "zh-CN" } });

await test("settings saved elsewhere (Zotero's Settings pane) apply to the open panel at once, settings screen included", async (p) => {
  await openSettings(p);
  const before = await settings(p);
  await sim(p, (a) => window.__zmc.sim.setSettingsElsewhere({ enterToSend: false, appearance: { ...a, glass: false, textSize: "large" } }), before.appearance);
  const zmc = await p.evaluate(() => ({ ...window.__zmc.shadow.querySelector(".zmc").dataset }));
  assert.deepEqual([zmc.glass, zmc.size], ["off", "large"], "the look follows");
  assert.equal(await p.getByRole("switch", { name: /Press Enter to send/ }).isChecked(), false, "the open settings screen re-renders");
  await p.getByRole("button", { name: "Back to the chat" }).click();
  await p.locator(".cin").fill("first");
  await p.locator(".cin").press("Enter");
  assert.equal(await p.locator(".cin").inputValue(), "first\n", "Enter-to-send off reached the composer");
});

const agentTab = async (p, name) => {
  if (await p.locator(".mdd__alist").count() === 0) await p.locator(".mdd__cur").click();
  return p.locator(".mdd__agent", { hasText: name });
};
const choose = async (p, name) => (await agentTab(p, name)).click();
await test("agent switch: an empty chat switches at once; a chat with messages asks first and is never cut silently", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .menu__item");
  assert.equal(await p.locator(".mdd__cur").innerText().then((t) => t.replace(/\s+/g, " ").trim()), "Agent Claude Code Ready", "one row: the current agent's full name (Ready for screen readers)");
  await p.locator(".mdd__cur").click();
  await p.locator('[data-id=":off"]').click();
  assert.deepEqual(await p.locator(".mdd__agent").evaluateAll((els) => els.map((e) => [e.querySelector(".mdd__an").textContent, e.dataset.state, e.getAttribute("aria-checked")])),
    [["Claude Code", "ok", "true"], ["Antigravity", "ok", "false"], ["pi", "ok", "false"], ["OpenCode", "ok", "false"], ["Codex", "bad", "false"], ["Custom", "bad", "false"]], "every agent, with the status detect() gave (Custom unconfigured, #813); those not set up last");
  // an agent that is not ready says why and stays unchosen
  await choose(p, "Codex");
  assert.match(await p.locator(".mdd__note").innerText(), /Codex isn't ready: codex is not installed/);
  const [note, row] = [await p.locator(".mdd__note").boundingBox(), await p.locator(".mdd__cur").boundingBox()];
  assert.ok(note.y + note.height <= row.y && row.y - (note.y + note.height) < 12, "the reason sits right above the Agent row");
  assert.equal(await sim(p, () => window.__zmc.host.getSettings().backend), "claude-code");
  // empty chat: at once, the list folds back to the row, and the dropdown now lists pi's models
  await choose(p, "pi");
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "pi");
  await p.waitForSelector('.mdd [role="menuitemradio"]:has-text("Small and fast")');
  assert.equal(await p.locator(".mdd__note").isVisible(), false);
  assert.deepEqual([await p.locator(".mdd__alist").count(), await p.locator(".mdd__cur .mdd__an").innerText(), await p.locator(".mdd__cur").getAttribute("aria-expanded")], [0, "pi", "false"]);
  assert.match(await p.locator(".pick--model").innerText(), /Provider default/);
  await p.keyboard.press("Escape");
  // with messages: an inline question; Cancel keeps everything
  await send(p, "hello");
  await done(p);
  await p.locator(".pick--model").click();
  await choose(p, "Claude Code");
  assert.equal(await p.locator(".mdd__note").innerText().then((t) => t.replace(/\s+/g, " ").trim()), "Switching starts a new chat with Claude Code. Start new chat Cancel");
  await p.getByRole("button", { name: "Cancel" }).click();
  assert.equal(await p.locator(".mdd__note").isVisible(), false);
  assert.deepEqual([await sim(p, () => window.__zmc.host.getSettings().backend), await p.locator(".msg").count() > 0], ["pi", true]);
  // Start new chat: the new agent, an empty chat, the dropdown stays open on the new agent's models
  await choose(p, "Claude Code");
  await p.getByRole("button", { name: "Start new chat" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "claude-code");
  await p.waitForSelector('.mdd [role="menuitemradio"]:has-text("Claude Sonnet")');
  assert.equal(await p.locator(".msg").count(), 0, "a new chat");
  assert.equal(await (await agentTab(p, "Claude Code")).getAttribute("aria-checked"), "true");
});

/** The Agent row's box, and whether it is the dropdown's last part (above it: the models, or the open list). */
const rowAt = (p) => p.evaluate(() => { const r = window.__zmc.shadow.querySelector(".mdd__cur"), b = r.getBoundingClientRect(), m = r.closest(".mdd").getBoundingClientRect(); return { top: b.top, bottom: b.bottom, last: m.bottom - b.bottom < 2 }; });
await test("agent row: at the bottom; the list opens above it in place of the models and the row never moves", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .menu__item");
  const row = p.locator(".mdd__cur");
  assert.equal(await row.getAttribute("aria-expanded"), "false");
  assert.equal(await row.getAttribute("title"), "Claude Code", "the full name in the tooltip");
  const at = await rowAt(p);
  assert.equal(at.last, true, "the row is the dropdown's last part, by the button");
  const effort = await p.locator(".mdd__eff").boundingBox();
  assert.ok(effort.y + effort.height <= at.top + 1, "the effort slider sits above the row");
  await row.click();
  assert.deepEqual(await rowAt(p), at, "opening the list leaves the row where it was");
  assert.deepEqual([await row.getAttribute("aria-expanded"), await row.getAttribute("aria-controls"), await p.locator("#zmc-agents").count(), await p.locator(".mdd__body").isVisible()], ["true", "zmc-agents", 1, false], "the models hide while the list is open");
  const list = await p.locator(".mdd__alist").boundingBox();
  assert.ok(list.y + list.height <= at.top + 1, "the list is above the row");
  assert.equal(await p.getByRole("radio", { name: /^pi Ready$/ }).count(), 1, "the status is part of each agent's name");
  assert.equal(await p.locator(".mdd__alist .mdd__st").count(), 0, "no status written out per row: Ready is for screen readers, Not set up is the fold's heading");
  assert.equal(await p.locator('[data-id=":off"] .menu__t').innerText(), "Not set up");
  assert.equal(await p.locator('.mdd__agent[data-id="codex"] .sr').textContent(), "Not set up", "a row not set up says so to screen readers");
  assert.equal(await p.getByRole("radio", { name: /^Codex Not set up$/, includeHidden: true }).count(), 1);
  assert.equal(await p.locator('.mdd__agent[data-id="pi"] .sr').innerText(), "Ready");
  assert.equal(await p.locator(".mdd__h").count(), 0, "no custom agent ready: no heading");
  assert.equal(await p.locator('#zmc-off').isVisible(), false, "the agents not set up stay folded");
  await p.locator('[data-id=":off"]').click();
  assert.deepEqual(await rowAt(p), at, "nor does opening the fold");
  await row.click();
  assert.deepEqual([await row.getAttribute("aria-expanded"), await p.locator(".mdd__alist").count(), await p.locator(".mdd__body").isVisible()], ["false", 0, true]);
  assert.deepEqual(await rowAt(p), at, "nor closing it");
  await row.click();
  await p.locator(".mdd__agent", { hasText: "Claude Code" }).click();
  assert.equal(await p.locator(".mdd__alist").count(), 0, "choosing the current agent just closes the list");
  assert.equal(await sim(p, () => window.__zmc.host.getSettings().backend), "claude-code");
});

await test("agent list under load at 300px: 5 built-in and 6 custom agents, full names, a Custom heading, nothing overflows", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .menu__item");
  assert.deepEqual(await p.evaluate(OVERFLOW), [], "collapsed");
  const cur = await p.evaluate(() => { const e = window.__zmc.shadow.querySelector(".mdd__cur .mdd__an"); return e.scrollWidth <= e.clientWidth; });
  assert.equal(cur, true, "the current agent's name is not cut");
  const at = await rowAt(p);
  await p.locator(".mdd__cur").click();
  assert.deepEqual(await rowAt(p), at, "a list taller than the models leaves the row in place too");
  const view = () => p.evaluate(() => {
    const s = window.__zmc.shadow, a = s.querySelector(".mdd__alist"), box = a.getBoundingClientRect();
    const seen = (sel) => { const r = s.querySelector(sel).getBoundingClientRect(); return r.top >= box.top - 1 && r.bottom <= box.bottom + 1; };
    return { top: a.scrollTop, max: a.scrollHeight - a.clientHeight, current: seen('.mdd__agent[aria-checked="true"]'), fold: seen('[data-id=":off"]'), first: s.querySelector("#zmc-off > *") && !s.querySelector("#zmc-off").hidden ? seen("#zmc-off > *") : null };
  });
  const before = await view();
  assert.deepEqual([before.top, before.current], [0, true], "the list opens at the top, on the current agent");
  await p.locator('[data-id=":off"]').click();
  assert.deepEqual(await rowAt(p), at, "and so does the fold");
  const opened = await view();
  assert.deepEqual([opened.fold, opened.first], [true, true], "the fold and its first agent show");
  const first = await p.evaluate(() => { const s = window.__zmc.shadow; return s.querySelector(".mdd__alist").getBoundingClientRect().bottom - s.querySelector("#zmc-off > *").getBoundingClientRect().bottom; });
  // the dropdown grows first (up to its cap); the list scrolls only if the first agent is still out of sight, and then just to it
  assert.ok(opened.top === 0 || Math.abs(first) < 2, `scrolled no further than the first agent not set up (scrollTop ${opened.top}, ${first}px above the list's edge)`);
  assert.ok(opened.top > 0 || opened.current, "the current agent stays in view unless the list had to scroll");
  await p.locator('[data-id=":off"]').click();
  const closed = await view();
  assert.ok(closed.top <= closed.max && closed.fold, "closing the fold leaves a list in range with the fold in view");
  await p.locator('[data-id=":off"]').click();
  assert.deepEqual(await p.evaluate(OVERFLOW), [], "open, with the fold");
  assert.equal(await p.locator(".mdd__h").innerText(), "Custom agents");
  const order = await p.locator(".mdd__alist > [role=radiogroup]:first-child > *").evaluateAll((els) => els.map((e) => e.dataset.id ?? `# ${e.textContent}`));
  assert.deepEqual(order, ["claude-code", "antigravity", "pi", "opencode", "# Custom agents", "custom", "custom-ollama", "custom-gemini", "custom-goose", "custom-qwen", "custom-mistral"]);
  assert.deepEqual(await p.locator("#zmc-off .mdd__an").allInnerTexts(), ["Codex", "Aider with Sonnet, lab server over SSH"], "the agents not set up, built-in first");
  assert.equal(await p.locator('[data-id=":off"] .mdd__n').innerText(), "2");
  const long = await p.locator('[data-id="custom-ollama"] .mdd__an').evaluate((e) => [e.textContent, e.scrollWidth <= e.clientWidth]);
  assert.deepEqual(long, ["Ollama llama3.3 70b (work GPU)", true], "a long name wraps, never cut");
  const box = await p.evaluate(() => { const a = window.__zmc.shadow.querySelector(".mdd__alist"); return [a.scrollWidth <= a.clientWidth, a.scrollHeight > a.clientHeight]; });
  assert.deepEqual(box, [true, true], "the list scrolls, never sideways");
  await p.keyboard.press("Escape");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".mdd").count(), 0, "the second Esc closes the dropdown");
}, { width: 300, params: { agents: "many" } });

await test("models: the first four in the catalog's order, the rest under More models; the current one always shows", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .menu__item");
  const names = () => p.locator('.mdd [role="menuitemradio"]').evaluateAll((els) => els.filter((e) => e.getClientRects().length).map((e) => e.querySelector(".menu__t").textContent));
  assert.deepEqual(await names(), ["Claude Opus", "Claude Sonnet", "Claude Haiku", "Claude Opus 4.1"]);
  assert.equal(await p.locator(".mdd__more").innerText().then((t) => t.replace(/\s+/g, " ").trim()), "More models 2");
  await p.locator(".mdd__more").click();
  assert.deepEqual((await names()).slice(4), ["Claude Sonnet 4", "Claude Haiku 3.5"], "expanded inline, in the same dropdown");
  await p.getByRole("menuitemradio", { name: /Haiku 3\.5/ }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().model["claude-code"] === "haiku-3-5");
  assert.match(await p.locator(".pick--model .pick__t").innerText(), /Haiku 3\.5/);
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .menu__item");
  assert.deepEqual(await names(), ["Claude Opus", "Claude Sonnet", "Claude Haiku", "Claude Opus 4.1", "Claude Haiku 3.5"], "the current model is shown without expanding");
  assert.equal(await p.locator('.mdd [aria-checked="true"] .menu__t').innerText(), "Claude Haiku 3.5");
  assert.match(await p.locator(".mdd__more").innerText(), /1/);
});

const BIG = { params: { pi: "big", backend: "pi" } };
const rowsShown = (p) => p.locator('.mdd [role="menuitemradio"], .mdd .mdd__h').evaluateAll((els) => els.map((e) => (e.classList.contains("mdd__h") ? `# ${e.textContent}` : e.querySelector(".menu__t").textContent + (e.getAttribute("aria-checked") === "true" ? " ✓" : "") + (e.querySelector(".mdd__tag") ? " [Default]" : ""))));
await test("models, a long catalog (pi, 418): pi's own default first and marked Default, the user's providers next, a search instead of More models", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  assert.deepEqual((await rowsShown(p)).slice(0, 7), ["MoonshotAI: Kimi K2.6 ✓ [Default]", "# my-cluster", "DeepSeek V4 Flash (4xH100)", "# ollama", "Qwen3 8B", "# openrouter", "Anthropic: Claude 3 Haiku"]);
  assert.equal(await p.locator('.mdd [role="menuitemradio"]').first().getAttribute("title"), "openrouter/moonshotai/kimi-k2.6", "the full id in the tooltip");
  assert.equal(await p.locator(".mdd__more").innerText().then((t) => t.replace(/\s+/g, " ").trim()), "Show all 338", "80 rows drawn, the rest behind Show all");
  assert.equal(await p.locator('.mdd [role="menuitemradio"]').count(), 80);
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.getAttribute("aria-checked")), "true", "it opens on the current model");
  assert.match(await p.locator(".pick--model .pick__t").innerText(), /^MoonshotAI: Kimi K2\.6$/, "the button drops the provider prefix too");
  // typing in the list searches; every word must match; the count shows; the field never moves
  const field = await p.locator(".mdd__search").boundingBox();
  await p.keyboard.type("claude opus 4");
  assert.equal(await p.locator(".mdd__qi").inputValue(), "claude opus 4");
  assert.deepEqual(await rowsShown(p), ["# openrouter", "Anthropic: Claude Opus 4", "Anthropic: Claude Opus 4.1", "Anthropic: Claude Opus 4.5", "Anthropic: Claude Opus 4.6", "Anthropic: Claude Opus 4.8"]);
  assert.equal(await p.locator(".mdd__qn").innerText(), "5 models");
  assert.equal(await p.locator(".mdd__more").count(), 0);
  assert.deepEqual(await p.locator(".mdd__search").boundingBox(), field, "the search field stays where it was");
  await p.keyboard.type("zz");
  assert.equal(await p.locator(".mdd__models .menu__note").innerText(), "No model matches");
  assert.equal(await p.locator(".mdd__qn").innerText(), "");
  // the clear button, then Esc clears first and closes second
  await p.locator(".mdd__qx").click();
  assert.equal(await p.locator(".mdd__qi").inputValue(), "");
  assert.equal(await p.locator('.mdd [role="menuitemradio"]').count(), 80);
  await p.keyboard.type("qwen3 8b");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".mdd__qi").inputValue(), "", "Esc clears the query");
  assert.equal(await p.locator(".mdd").count(), 1, "and keeps the dropdown open");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".mdd").count(), 0, "a second Esc closes it");
  // Show all draws the rest
  await p.locator(".pick--model").click();
  await p.locator(".mdd__more").click();
  assert.equal(await p.locator('.mdd [role="menuitemradio"]').count(), 418);
}, BIG);

await test("models, long catalog: Down moves into the results, Enter picks; choosing the default again saves no choice", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  await p.keyboard.press("/");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.classList.contains("mdd__qi")), true, "/ goes to the search field");
  await p.keyboard.type("deepseek v4");
  await p.keyboard.press("ArrowDown");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.querySelector(".menu__t")?.textContent), "DeepSeek V4 Flash (4xH100)", "Down moves into the results, the user's own provider first");
  await p.keyboard.press("ArrowUp");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.classList.contains("mdd__qi")), true, "Up from the first result is the field");
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => window.__zmc.host.getSettings().model.pi === "my-cluster/deepseek-v4-flash");
  assert.equal(await p.locator(".mdd").count(), 0, "Enter picks the first match and closes");
  assert.match(await p.locator(".pick--model .pick__t").innerText(), /^DeepSeek V4 Flash/);
  // the choice is pinned first, the agent's default second with its label; choosing it clears the choice
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  assert.deepEqual((await rowsShown(p)).slice(0, 3), ["DeepSeek V4 Flash (4xH100) ✓", "MoonshotAI: Kimi K2.6 [Default]", "# ollama"]);
  assert.equal(await p.locator('.mdd [role="menuitemradio"]').nth(1).locator(".menu__d").innerText(), "openrouter", "a pinned row says its provider");
  await p.locator('.mdd [role="menuitemradio"]').nth(1).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().model.pi === "");
  assert.match(await p.locator(".pick--model .pick__t").innerText(), /^MoonshotAI: Kimi K2\.6$/);
  // the settings screen says the same: Default (pi's own), not listed twice
  await openSettings(p);
  const opts = await p.locator('section[aria-label="Agent"] select[aria-label="Model"] option').evaluateAll((os) => os.map((o) => [o.value, o.textContent, o.selected]));
  assert.deepEqual(opts[0], ["", "Default (openrouter/MoonshotAI: Kimi K2.6)", true]);
  assert.equal(opts.filter(([v]) => v === "openrouter/moonshotai/kimi-k2.6").length, 0, "the default is the Default option only");
  assert.equal(opts.length, 418);
}, BIG);

await test("models, long catalog in a live chat: a pick switches the session; Default switches it back to the agent's own model", async (p) => {
  await send(p, "hello");
  await done(p);
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  await p.keyboard.type("qwen");
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => window.__zmc.host.getSettings().model.pi === "ollama/qwen3-8b");
  assert.equal(await p.evaluate(() => window.__zmc.panel && window.__zmc.shadow.querySelector(".pick--model .pick__t").textContent), "Qwen3 8B");
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  await p.locator('.mdd [role="menuitemradio"]', { hasText: "Kimi K2.6" }).first().click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().model.pi === "" && /Kimi K2\.6/.test(window.__zmc.shadow.querySelector(".pick--model").textContent));
}, BIG);

await test("models, long catalog: a keystroke over 418 models repaints within budget", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  const ms = await p.evaluate(() => {
    const input = window.__zmc.shadow.querySelector(".mdd__qi");
    const times = [];
    for (const q of ["a", "an", "ant", "anth", "o", "op", "ope", "open", "", "g", "gl", "glm", "glm 5", ""]) {
      const t = performance.now();
      input.value = q;
      input.dispatchEvent(new Event("input"));
      window.__zmc.shadow.querySelector(".mdd__models").getBoundingClientRect(); // force layout
      times.push(performance.now() - t);
    }
    return times;
  });
  const worst = Math.max(...ms);
  console.log(`  keystroke to laid-out list over 418 models: median ${ms.sort((a, b) => a - b)[ms.length >> 1].toFixed(1)} ms, worst ${worst.toFixed(1)} ms`);
  assert.ok(worst < 32, `a keystroke took ${worst.toFixed(1)} ms`);
}, BIG);

await test("models, long catalog at 300px: the dropdown stays inside the composer, nothing overflows sideways", async (p) => {
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .mdd__qi");
  await p.keyboard.type("claude");
  const g = await p.evaluate(() => {
    const q = (s) => window.__zmc.shadow.querySelector(s), r = (s) => q(s).getBoundingClientRect();
    const d = r(".mdd"), c = r(".composer"), list = q(".mdd__models");
    return { inside: d.left >= c.left - 1 && d.right <= c.right + 1, noSideScroll: list.scrollWidth <= list.clientWidth, field: r(".mdd__qi").width > 120, scrolls: list.scrollHeight > list.clientHeight };
  });
  assert.deepEqual(g, { inside: true, noSideScroll: true, field: true, scrolls: true });
}, { width: 300, ...BIG });

await test("model dropdown: the keyboard opens it, moves through agents, models and effort, and Esc gives the focus back", async (p) => {
  const focused = () => p.evaluate(() => { const a = window.__zmc.shadow.activeElement; return a ? (a.querySelector?.(".menu__t")?.textContent ?? a.dataset.id ?? a.getAttribute("role") ?? a.className) : null; });
  await p.waitForFunction(() => /Sonnet/.test(window.__zmc.shadow.querySelector(".pick--model").textContent));
  await p.locator(".pick--model").focus();
  await p.keyboard.press("Enter");
  await p.waitForSelector(".mdd .menu__item");
  await p.waitForFunction(() => window.__zmc.shadow.activeElement?.getAttribute("aria-checked") === "true");
  assert.equal(await focused(), "Claude Sonnet", "the current model has the focus");
  await p.keyboard.press("ArrowDown");
  assert.equal(await focused(), "Claude Haiku");
  await p.keyboard.press("ArrowUp"); await p.keyboard.press("ArrowUp"); await p.keyboard.press("ArrowUp");
  assert.equal(await focused(), ":row", "up from the first model is the Agent row");
  await p.keyboard.press("Enter");
  assert.equal(await focused(), "claude-code", "Enter opens the agent list on the current agent");
  await p.keyboard.press("ArrowDown");
  assert.equal(await focused(), "antigravity");
  await p.keyboard.press("ArrowDown"); await p.keyboard.press("ArrowDown");
  assert.equal(await focused(), "opencode", "up and down move between agents without choosing one");
  assert.equal(await sim(p, () => window.__zmc.host.getSettings().backend), "claude-code");
  await p.keyboard.press("ArrowDown");
  assert.equal(await focused(), "Not set up", "then the fold of agents not set up");
  await p.keyboard.press(" ");
  await p.keyboard.press("ArrowDown");
  assert.equal(await focused(), "codex", "Space opens it; its agents join the walk");
  await p.keyboard.press("Escape");
  assert.deepEqual([await focused(), await p.locator(".mdd").count(), await p.locator(".mdd__alist").count()], [":row", 1, 0], "Esc closes the list first, back on the row");
  await p.keyboard.press("ArrowUp");
  assert.equal(await focused(), "slider", "up from the top wraps to the effort slider");
  await p.keyboard.press("ArrowRight");
  await p.waitForFunction(() => window.__zmc.host.getSettings().effort["claude-code"] === "high");
  assert.equal(await focused(), "slider", "left and right move the slider, the focus stays");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".mdd").count(), 0);
  assert.equal(await p.evaluate(() => window.__zmc.shadow.activeElement?.classList.contains("pick--model")), true, "Esc returns the focus to the button");
  await p.keyboard.press(" ");
  await p.waitForSelector(".mdd");
});

await test("model dropdown at 300px: one button beside the ring and the mode; the model name truncates first", async (p) => {
  await sim(p, () => { window.__zmc.sim.contextUsage = { used: 62000, size: 200000 }; });
  await send(p, "hello");
  await done(p);
  await p.waitForSelector(".cmeter:not([hidden])");
  const g = await p.evaluate(() => {
    const q = (s) => window.__zmc.shadow.querySelector(s), r = (s) => q(s).getBoundingClientRect();
    const parts = [".pick--model", ".cmeter", ".pick--mode", ".send"].map((s) => [s, r(s)]);
    const overlap = parts.some(([, a], i) => parts.slice(i + 1).some(([, b]) => a.right > b.left + 0.5));
    const t = q(".pick--model .pick__t"), e = q(".pick--model .pick__e");
    return { overlap, inside: parts.every(([, x]) => x.right <= r(".composer").right && x.width > 0), modelCut: t.scrollWidth > t.clientWidth, effortWhole: e.scrollWidth <= e.clientWidth, effort: e.textContent };
  });
  assert.deepEqual(g, { overlap: false, inside: true, modelCut: true, effortWhole: true, effort: "Medium" });
  await p.locator(".pick--model").click();
  await p.waitForSelector(".mdd .eff__track");
  const m = await p.evaluate(() => { const r = (s) => window.__zmc.shadow.querySelector(s).getBoundingClientRect(); const d = r(".mdd"), c = r(".composer"), b = r(".pick--model"); return { inside: d.left >= c.left - 1 && d.right <= c.right + 1, above: d.bottom <= b.top + 1 }; });
  assert.deepEqual(m, { inside: true, above: true }, "the dropdown sits above its button, inside the composer");
}, { width: 300 });

await test("opening the panel starts no agent to read its options; they come from the chat's own session", async (p) => {
  // Nothing kept from an earlier run (the catalogDelay scenario): the pickers wait, no agent is started to fill them.
  await p.waitForTimeout(400);
  assert.equal(await sim(p, () => window.__zmc.sim.catalogReads), 0, "nothing was started to ask");
  assert.equal(await p.locator(".pick--mode").isVisible(), false, "no permission modes known yet");
  // The composer takes the focus: the chat's session starts, and says what its agent offers.
  await p.locator(".cin").click();
  await p.waitForFunction(() => /Sonnet/.test(window.__zmc.shadow.querySelector(".pick--model").textContent));
  await p.waitForSelector(".pick--mode:not([hidden])");
  await p.locator(".pick--model").click();
  await p.waitForSelector('.mdd [role="menuitemradio"]');
  assert.equal(await sim(p, () => window.__zmc.sim.catalogReads), 0, "the menu lists the session's models; still nothing was started to ask");
}, { params: { catalogDelay: 50 } });

await test("a model menu opened before any session reads the options once, on demand", async (p) => {
  assert.equal(await sim(p, () => window.__zmc.sim.catalogReads), 0);
  await p.locator(".pick--model").focus(); // not the composer: no session starts
  await p.keyboard.press("Enter");
  await p.waitForSelector('.mdd [role="menuitemradio"]');
  assert.equal(await sim(p, () => window.__zmc.sim.catalogReads), 1);
}, { params: { catalogDelay: 50 } });

await test("Codex Fast: switch, menu icons and composer fit at 300px, hidden for an API key", async (p) => {
  await sim(p, () => {
    const { host, sim } = window.__zmc;
    Object.assign(sim.statuses.find((s) => s.id === "codex"), { available: true, account: "ChatGPT" });
    const start = host.runtime.start;
    host.runtime.start = async (opts) => {
      const session = await start(opts);
      let fast = opts.fast ?? false;
      session.currentFast = () => fast;
      session.setFast = async (on) => { fast = on; };
      return session;
    };
    sim.setSettingsElsewhere({ backend: "codex" });
  });
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".stat__t")?.textContent === "ChatGPT");
  const picker = p.locator(".pick--model");
  const fast = p.locator('.mdd [role="switch"]');
  await picker.click();
  assert.equal(await fast.getAttribute("aria-checked"), "false");
  await fast.click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().codexFast === true);
  assert.match(await picker.getAttribute("aria-label"), /Fast/);
  await picker.click();
  assert.equal(await fast.getAttribute("aria-checked"), "true");
  const sizes = await p.locator('.mdd [role="switch"] > svg, .pick--model > svg:not(.pick__chev)').evaluateAll((icons) =>
    icons.map((svg) => { const r = svg.getBoundingClientRect(); return [r.width, r.height]; }));
  assert.deepEqual(sizes, [[14, 14], [14, 14], [14, 14]], "the two bolts and the check mark have bounded dimensions");
  assert.deepEqual(await p.evaluate(OVERFLOW), []);
  await fast.click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().codexFast === false);
  assert.doesNotMatch(await picker.getAttribute("aria-label"), /Fast/);
  await sim(p, () => {
    const { sim } = window.__zmc;
    sim.statuses.find((s) => s.id === "codex").account = "API key";
    sim.setSettingsElsewhere({});
  });
  await picker.click();
  await p.waitForSelector('.mdd [role="menuitemradio"]');
  assert.equal(await fast.count(), 0, "CLI account takes precedence over the subscription preference");
}, { width: 300 });

await test("settings: Antigravity uses the CLI subscription and offers translation in chat only", async (p) => {
  await openSettings(p);
  const agent = p.locator('section[aria-label="Agent"]');
  await agent.locator(".seg__opt", { hasText: /^Antigravity$/ }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "antigravity");
  await agent.getByText("Subscription", { exact: true }).waitFor();
  assert.equal((await settings(p)).auth.antigravity, "subscription");
  assert.match(await agent.innerText(), /agy acp --login/);
  assert.equal(await agent.locator('.seg__opt:has-text("API key"), input[type="password"]').count(), 0);
  const translation = p.locator('section[aria-label="Translate"]');
  assert.match(await translation.innerText(), /ask the chat to translate/i);
  assert.equal(await translation.getByRole("switch").count(), 0);
  assert.deepEqual(await p.evaluate(OVERFLOW), []);
}, { width: 300 });

await test("settings: the agent section shows loading, then the catalog; a failing backend shows an error with Try again", async (p) => {
  await p.locator('button[aria-label="Settings"]').click();
  await p.waitForSelector(".sk-group");
  await p.waitForSelector('section[aria-label="Agent"] .field', { timeout: 6000 });
  assert.equal(await p.locator(".sk-group").count(), 0);
  assert.equal(await p.locator(".radio").count(), 5);
  await p.locator(".seg__opt", { hasText: /^Codex$/ }).first().click();
  await p.waitForSelector(".inlineerr");
  assert.match(await p.locator(".inlineerr").innerText(), /not installed/);
  await sim(p, () => { window.__zmc.sim.statuses[1].available = true; });
  await p.getByRole("button", { name: "Try again" }).click();
  await p.waitForSelector(".radio");
  assert.deepEqual(await p.locator(".radio__t").allInnerTexts(), ["Read only", "Workspace write", "Agent", "Full access"]);
  await p.locator(".radio", { hasText: "Read only" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().mode.codex === "read-only");
  assert.equal((await settings(p)).mode["claude-code"], "");
  await p.locator('section[aria-label="Agent"] .field', { hasText: "Model" }).locator("select").selectOption("gpt-5");
  await p.waitForFunction(() => window.__zmc.host.getSettings().model.codex === "gpt-5");
}, { params: { catalogDelay: 1200 } });

await test("settings: Translate: the switch, the target language, and the model from the catalog the screen already read", async (p) => {
  await openSettings(p);
  const card = p.locator('section[aria-label="Translate"]');
  await card.scrollIntoViewIfNeeded();
  const sw = card.getByRole("switch", { name: /Show Translate when text is selected/ });
  assert.equal(await sw.isChecked(), true, "on by default");
  await sw.click();
  assert.equal((await settings(p)).translate, false);
  await sw.click();
  assert.equal((await settings(p)).translate, true);

  const lang = card.getByRole("combobox", { name: "Translate into" });
  const langs = await lang.locator("option").allInnerTexts();
  assert.equal(langs.length, 18);
  assert.deepEqual(langs.slice(0, 5), ["English", "中文 (简体)", "中文 (繁體)", "日本語", "한국어"], "named as each language names itself");
  assert.equal(await lang.inputValue(), "en");
  await lang.selectOption("zh-Hans");
  assert.equal((await settings(p)).translateTo, "zh-Hans");

  const model = card.getByRole("combobox", { name: "Model" });
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll('section[aria-label="Translate"] select[aria-label="Model"] option').length > 1);
  assert.deepEqual(await model.locator("option").allInnerTexts(), ["Fastest available (recommended)", "Claude Opus", "Claude Sonnet", "Claude Haiku", "Claude Opus 4.1", "Claude Sonnet 4", "Claude Haiku 3.5"]);
  assert.equal(await model.inputValue(), "", "Fastest available is the default");
  await model.selectOption("haiku");
  assert.deepEqual((await settings(p)).translateModel, { "claude-code": "haiku", codex: "", antigravity: "", pi: "", opencode: "" }, "saved per agent");
  assert.equal((await settings(p)).model["claude-code"], "", "the chat's model is another setting");

  // Another agent: its own models, and its own (default) choice.
  await p.locator(".seg__opt", { hasText: /^pi$/ }).first().click();
  await p.waitForFunction(() => window.__zmc.shadow.querySelector('section[aria-label="Translate"] select[aria-label="Model"] option[value="small"]'));
  assert.deepEqual(await card.getByRole("combobox", { name: "Model" }).locator("option").allInnerTexts(), ["Fastest available (recommended)", "Provider default", "Small and fast"]);
  assert.equal(await card.getByRole("combobox", { name: "Model" }).inputValue(), "");
});

await test("settings: Translate's model list shows only the default when no catalog is known (nothing is started to fill it)", async (p) => {
  await sim(p, () => { window.__zmc.sim.catalogFails = ["claude-code"]; });
  await p.locator('button[aria-label="Settings"]').click();
  await p.waitForSelector(".inlineerr");
  const model = p.locator('section[aria-label="Translate"]').getByRole("combobox", { name: "Model" });
  assert.deepEqual(await model.locator("option").allInnerTexts(), ["Fastest available (recommended)"]);
  // a choice saved earlier stays visible (by its id) rather than silently showing the default
  await sim(p, () => window.__zmc.host.setSettings({ translateModel: { ...window.__zmc.host.getSettings().translateModel, "claude-code": "haiku" } }));
  await p.locator('section[aria-label="Translate"]').getByRole("switch").click();
  assert.deepEqual(await model.locator("option").allInnerTexts(), ["Fastest available (recommended)", "haiku"]);
  assert.equal(await model.inputValue(), "haiku");
});

await test("settings: clear history takes the open chat with it (it is one of the saved chats)", async (p) => {
  await send(p, "hello");
  await done(p);
  await openSettings(p);
  await p.getByRole("button", { name: "Clear all history" }).click();
  await p.getByRole("button", { name: "Delete all" }).click();
  await p.waitForFunction(() => window.__zmc.sim.data.cleared === 1);
  await p.locator(".vw__head button").first().click();
  await p.waitForSelector(".chat:not([hidden])");
  assert.equal(await p.locator(".msg").count(), 0, "the chat that was open is gone, like the rest");
  await p.getByRole("button", { name: "History" }).click();
  assert.equal(await p.locator(".hrow").count(), 0, "and it does not come back into the list");
});

await test("settings: clear history and reset settings ask first, then reach the host", async (p) => {
  await openSettings(p);
  await toggle(p, /Expand tool steps/);
  await p.getByRole("button", { name: "Clear all history" }).click();
  await p.getByRole("button", { name: "Cancel" }).click();
  assert.equal(await sim(p, () => window.__zmc.sim.data.cleared), 0, "cancel does nothing");
  await p.getByRole("button", { name: "Clear all history" }).click();
  await p.getByRole("button", { name: "Delete all" }).click();
  await p.waitForFunction(() => window.__zmc.sim.data.cleared === 1);
  await p.getByRole("button", { name: "Open", exact: true }).click();
  assert.equal(await sim(p, () => window.__zmc.sim.data.revealed), 1);
  await p.getByRole("button", { name: "Reset settings" }).click();
  await p.getByRole("button", { name: "Reset", exact: true }).click();
  await p.waitForFunction(() => window.__zmc.sim.data.resets === 1);
  assert.equal((await settings(p)).expandTools, false);
  assert.match(await p.locator(".about").innerText(), /Zotero Agent 0\.1\.0/);
  await p.keyboard.press("Escape");
  await p.locator('button[aria-label="History"]').click();
  await p.waitForSelector(".vempty");
});

const dragData = (p, text) => p.evaluateHandle((t) => { const d = new DataTransfer(); d.setData("text/plain", t); return d; }, text);
const fire = (p, type, dt) => p.evaluate(([type, dt]) => window.__zmc.shadow.querySelector(".composer").dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true })), [type, dt]);

await test("drop on the composer: dragover state without layout shift, chips added pinned via host.dropChips, junk ignored", async (p) => {
  const box = () => p.locator(".composer").boundingBox();
  const before = await box();
  const dt = await dragData(p, "zmc-item:PAGER003\nzmc-item:LUND2021");
  await fire(p, "dragenter", dt);
  await fire(p, "dragover", dt);
  assert.ok(await p.locator(".composer--drop .dropveil").isVisible());
  assert.match(await p.locator(".dropveil").innerText(), /Drop to add/);
  assert.deepEqual(await box(), before, "no layout shift while dragging");
  await fire(p, "dragleave", dt);
  assert.equal(await p.locator(".composer--drop").count(), 0, "dragleave cleans up");
  await fire(p, "dragenter", dt);
  await fire(p, "drop", dt);
  await p.waitForSelector(".chip--pinned:not(.chip--auto)");
  assert.equal(await p.locator(".composer--drop").count(), 0);
  assert.equal(await p.locator(".cchips .chip:not(.chip--auto)").count(), 2);
  assert.equal(await p.locator(".chip--pinned:not(.chip--auto)").count(), 2);
  const junk = await dragData(p, "just some text");
  await fire(p, "drop", junk);
  await p.waitForTimeout(100);
  assert.equal(await p.locator(".cchips .chip:not(.chip--auto)").count(), 2, "an empty result adds nothing");
  await send(p, "what do these say?");
  await done(p);
  assert.match(await sim(p, () => window.__zmc.sim.prompts[0].text), /Pager 2003[\s\S]*Lundberg 2021/);
  assert.equal(await p.locator(".cchips .chip:not(.chip--auto)").count(), 0, "sent once, they leave the composer");
  assert.match(await p.locator(".msg--user .ubub__chips").innerText(), /Pager 2003[\s\S]*Lundberg 2021/, "the message shows them");
  await send(p, "and now?");
  await done(p);
  assert.match(await sim(p, () => window.__zmc.sim.prompts[1].text), /Still open, unchanged[^\n]*Pager 2003/, "pinned drops are still named to the agent");
  assert.equal(await p.locator(".msg--user").last().locator(".ubub__chips .chip").count(), 0, "and not shown again");
  await p.locator('button[aria-label="New chat"]').click();
  assert.equal(await p.locator(".cchips .chip:not(.chip--auto)").count(), 0, "a new chat starts clean");
});

// A picture as a File, the way a screenshot arrives on the clipboard (always "image.png") or a dragged file.
const pictureData = (p, { w, h, name }) => p.evaluateHandle(async ([w, h, name]) => {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"); g.fillStyle = "#3a6"; g.fillRect(0, 0, w, h);
  const blob = await new Promise((r) => c.toBlob(r, "image/png"));
  const d = new DataTransfer(); d.items.add(new File([blob], name, { type: "image/png" })); return d;
}, [w, h, name]);

await test("attachments: + selects multiple files, allows removal and sends the rest once without a typed question", async (p) => {
  const chosen = p.waitForEvent("filechooser");
  await p.locator('button[aria-label="Add a source"]').click();
  await p.locator(".pop__files").click();
  const picker = await chosen;
  assert.ok(picker.isMultiple());
  const doc = "paragraph\n".repeat(400) + "last line";
  await picker.setFiles([
    { name: "report.txt", mimeType: "text/plain", buffer: Buffer.from(doc) },
    { name: "discard.md", mimeType: "text/markdown", buffer: Buffer.from("private line") },
  ]);
  await p.locator(".cchips .chip", { hasText: "discard.md" }).locator(".chip__x").click();
  assert.deepEqual(await p.evaluate(OVERFLOW), []);
  await p.locator(".send").click();
  await done(p);
  const first = await sim(p, () => window.__zmc.sim.prompts[0].text);
  assert.ok(first.includes(doc));
  assert.doesNotMatch(first, /discard\.md|private line/);
  assert.match(first, /Describe the attached material\./);
  assert.equal(await p.locator(".cchips .chip").count(), 0);
  assert.equal(await p.locator(".ubub__chips .chip").innerText(), "report.txt");
  await send(p, "next");
  await p.waitForFunction(() => window.__zmc.sim.prompts.length === 2);
  assert.doesNotMatch(await sim(p, () => window.__zmc.sim.prompts[1].text), /report\.txt|last line/);
}, { width: 300, height: 610, params: { ctx: "none" } });

await test("attachments: a pending PDF stays with its draft and blocks sending while it loads", async (p) => {
  await p.locator(".cin").fill("First draft");
  const pdf = await p.evaluateHandle(() => {
    window.__zmc.host.extractPDF = () => new Promise(resolve => { window.releasePDF = resolve; });
    const dt = new DataTransfer();
    dt.items.add(new File(["sample"], "source.pdf", { type: "application/pdf" }));
    return dt;
  });
  await fire(p, "drop", pdf);
  await p.waitForSelector(".file-status:not([hidden])");
  await p.locator(".cin").press("Enter");
  assert.ok(await p.locator(".send").isDisabled());
  await p.locator('button[aria-label="New chat"]').click();
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".tabs__label").length === 2);
  await p.evaluate(() => window.releasePDF("synthetic text"));
  assert.equal(await p.locator(".cchips .chip").count(), 0);
  assert.equal(await sim(p, () => window.__zmc.sim.prompts.length), 0);
  await p.locator(".tabs__label").first().click();
  await p.waitForSelector('.cchips .chip:has-text("source.pdf")');
  await p.locator(".cin").press("Enter");
  await done(p);
  assert.match(await sim(p, () => window.__zmc.sim.prompts[0].text), /synthetic text[\s\S]*First draft/);
}, { params: { ctx: "none" } });

await test("attachments: a mixed paste fails as a whole and cannot silently send the draft", async (p) => {
  await p.locator(".cin").fill("My draft");
  await p.evaluate(() => {
    const dt = new DataTransfer();
    dt.items.add(new File(["valid"], "ok.txt", { type: "text/plain" }));
    dt.items.add(new File(["binary"], "bad.bin", { type: "application/octet-stream" }));
    window.__zmc.shadow.querySelector(".cin").dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, cancelable: true }));
  });
  await p.waitForSelector(".file-status button");
  assert.equal(await p.locator(".cchips .chip").count(), 0);
  await p.locator(".cin").press("Enter");
  assert.equal(await p.locator(".cin").inputValue(), "My draft");
  assert.equal(await sim(p, () => window.__zmc.sim.prompts.length), 0);
  await p.locator(".file-status button").click();
  assert.ok(await p.locator(".send").isEnabled());
}, { params: { ctx: "none" } });

await test("a pasted or dropped picture becomes an image chip, scaled to 1568 px, sent once with the next message", async (p) => {
  const shot = await pictureData(p, { w: 3200, h: 1000, name: "image.png" });
  await p.evaluate((dt) => window.__zmc.shadow.querySelector(".cin").dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true })), shot);
  await p.waitForSelector(".thumb .thumb__img");
  assert.equal(await p.locator(".thumb").getAttribute("title"), "Image", "a screenshot's generic name is not shown");
  await p.locator("button.thumb__main").click();
  await p.waitForSelector(".lb .lb__img");
  assert.equal(await p.locator(".lb .lnk").count(), 0, "a picture has no Go to Page");
  await p.locator(".lb__x").click();
  assert.equal(await p.locator(".cin").inputValue(), "", "no text was pasted");
  const fig = await pictureData(p, { w: 40, h: 30, name: "figure-3.png" });
  await fire(p, "drop", fig);
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".thumb").length === 2);
  await send(p, "what is in these?");
  await done(p);
  const sent = await sim(p, () => window.__zmc.sim.prompts[0]);
  assert.equal(sent.images.length, 2);
  const sizes = await p.evaluate((imgs) => Promise.all(imgs.map(async (i) => { const b = await createImageBitmap(await (await fetch(`data:image/png;base64,${i.data}`)).blob()); return [b.width, b.height]; })), sent.images);
  assert.deepEqual(sizes, [[1568, 490], [40, 30]], "the long edge is capped, small pictures keep their size");
  assert.match(sent.text, /image: figure-3\.png/);
  assert.equal(await p.locator(".thumb").count(), 0, "pictures are for that message only");
});

await test("a citation chip keeps its trailing punctuation: no line starts with a lone . , ; :", async (p) => {
  await sim(p, () => { window.__zmc.sim.nextAnswer = "Prose that goes on for a while so the line is nearly full before it reaches the chip [Pager et al. 2009, p.8](zotero://open-pdf/library/items/PAGER009?page=8). Next [Quillian 2017](zotero://select/library/items/QUIL2017), then more words [A 2020](zotero://select/library/items/AAAAAAAA); done."; });
  for (const w of [300, 320, 360, 420, 480]) {
    await p.setViewportSize({ width: w, height: 760 });
    await send(p, "x");
    await done(p);
    const split = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".md-nobr")].filter((n) => new Set([...n.getClientRects()].map((r) => Math.round(r.top))).size > 1).length);
    assert.equal(split, 0, `a chip and its punctuation split across lines at ${w}px`);
    await sim(p, () => { window.__zmc.sim.nextAnswer = "Prose that goes on for a while so the line is nearly full before it reaches the chip [Pager et al. 2009, p.8](zotero://open-pdf/library/items/PAGER009?page=8). Next [Quillian 2017](zotero://select/library/items/QUIL2017), then more words [A 2020](zotero://select/library/items/AAAAAAAA); done."; });
  }
  assert.equal(await p.locator(".md-nobr").count() > 0, true);
});

await test("settings: chat folder choose, cancel and use default; the section explains itself", async (p) => {
  await openSettings(p);
  const folder = () => p.locator(".folder__p").innerText();
  assert.equal(await folder(), "/Users/you/Documents/Zotero-Agent");
  await p.getByRole("button", { name: "Use default" }).isDisabled().then((d) => assert.ok(d, "nothing to reset yet"));
  await p.getByRole("button", { name: "Choose…" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().chatFolder.endsWith("paper-notes"));
  assert.match(await folder(), /^\/Users\/you\/…\/paper-notes$/);
  assert.equal(await p.locator('section[aria-label="Chat folder"] .folder').getAttribute("title"), "/Users/you/Documents/Projects/hiring-audits/paper-notes");
  await sim(p, () => { window.__zmc.sim.pickFolder = null; });
  await p.getByRole("button", { name: "Choose…" }).click();
  await p.waitForTimeout(150);
  assert.match(await sim(p, () => window.__zmc.host.getSettings().chatFolder), /paper-notes$/, "cancel keeps it");
  await p.getByRole("button", { name: "Open", exact: true }).click();
  assert.equal(await sim(p, () => window.__zmc.sim.data.revealed), 1);
  assert.match(await p.locator("section.sec", { hasText: "Chat folder" }).innerText(), /remembers its own folder[\s\S]*\.claude\/skills and AGENTS\.md/);
  await p.getByRole("button", { name: "Use default" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().chatFolder === "");
  assert.equal(await folder(), "/Users/you/Documents/Zotero-Agent");
});

await test("history: each chat shows its folder; Copy terminal command copies the backend's command and says Copied; a resumed chat starts in its own folder", async (p) => {
  await p.evaluate(() => { window.__copied = []; Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t) => { window.__copied.push(t); } }, configurable: true }); });
  await p.locator('button[aria-label="History"]').click();
  await p.waitForSelector(".hrow__main");
  assert.match(await p.locator(".hist__note").innerText(), /Don't run it in both places at once/);
  const row = p.locator(".hist__all .hrow", { hasText: "Which papers cite Pager" });
  assert.equal(await row.locator(".hrow__f").getAttribute("title"), "/Users/you/Documents/Projects/hiring-audits/paper-notes");
  assert.match(await row.locator(".hrow__f").innerText(), /…\/paper-notes|paper-notes/);
  await row.hover();
  await row.getByRole("button", { name: /Copy terminal command/ }).click();
  await p.waitForSelector(".hrow__copied");
  assert.match(await p.locator(".hrow__copied").innerText(), /Copied/);
  assert.deepEqual(await p.evaluate(() => window.__copied), [`cd '/Users/you/Documents/Projects/hiring-audits/paper-notes' && codex resume agent-s2`]);
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".hrow__copied"), null, { timeout: 4000 });
  await row.locator(".hrow__main").click();
  await p.waitForSelector(".msg--assistant");
  await send(p, "and one more");
  await p.waitForFunction(() => window.__zmc.sim.preparedCwd.length > 0);
  assert.deepEqual(await sim(p, () => window.__zmc.sim.preparedCwd), ["/Users/you/Documents/Projects/hiring-audits/paper-notes"]);
  await done(p);
  await p.locator('button[aria-label="New chat"]').click();
  await send(p, "fresh");
  await p.waitForFunction(() => window.__zmc.sim.preparedCwd.length === 2);
  assert.equal((await sim(p, () => window.__zmc.sim.preparedCwd))[1], undefined, "a new chat uses the setting");
});

await test("welcome: first run shows it instead of the chat; the checks settle one by one; a failing check is fixed in place; Start chatting hands over", async (p) => {
  assert.equal(await p.locator(".cin").isVisible(), false, "the chat is not showing yet");
  assert.match(await p.locator(".wel h2").innerText(), /Chat with your library/);
  assert.deepEqual(await p.locator(".wcard__t").allTextContents(), ["Claude Code", "Codex", "Antigravity", "pi", "OpenCode", "Custom"]);
  assert.equal(await p.locator(".wcard[aria-checked=true]").innerText().then((t) => t.split("\n")[0]), "Claude Code");
  await p.waitForSelector(".wrow--pending");
  await p.waitForSelector(".wrow--bad", { timeout: 4000 });
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".wrow--pending"));
  assert.equal(await p.locator(".wrow--bad").count(), 1);
  assert.match(await p.locator(".wrow--bad").innerText(), /zotero-cli/);
  assert.equal(await p.locator(".wfoot .btn--solid").count(), 0, "not ready: no primary button yet");
  await p.locator(".wrow--bad .btn").click();
  await p.waitForSelector(".wready", { timeout: 6000 });
  assert.match(await p.locator(".wready").innerText(), /All set. You'll chat with Claude Code \(Claude Max\)/);
  assert.ok(await p.locator(".mark--ready").count(), "the logo celebrates");
  await p.locator(".wfoot .btn--solid").click();
  await p.locator(".cin").waitFor({ state: "visible" });
  assert.equal(await p.locator(".wel").count(), 0);
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().welcomed), true);
  await send(p, "hello");
  await done(p);
}, { params: { welcome: "1", doctor: "cli" } });

await test("welcome: choosing an agent changes the backend; an agent that is not ready says what to do; Esc does not skip it; Skip setup does", async (p) => {
  await p.locator(".wcard", { has: p.getByText("pi", { exact: true }) }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "pi");
  assert.equal(await p.locator(".wcard[aria-checked=true]").count(), 1);
  await p.locator(".wcard", { hasText: "Codex" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "codex");
  assert.match(await p.locator(".wel__hint").first().innerText(), /codex login/);
  assert.match(await p.locator(".wcard--on").innerText(), /codex is not installed/);
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".wel").count(), 1);
  await p.getByRole("button", { name: "Settings" }).first().click();
  await p.waitForSelector("section.sec");
  await p.keyboard.press("Escape");
  await p.waitForSelector(".wel");
  await p.locator(".wfoot__skip").click();
  await p.locator(".cin").waitFor({ state: "visible" });
  assert.equal(await p.evaluate(() => window.__zmc.host.getSettings().welcomed), true);
}, { params: { welcome: "1" } });

await test("welcome: if the chosen agent is unusable and another works, it starts on the one that works", async (p) => {
  await p.waitForFunction(() => window.__zmc.host.getSettings().backend === "pi");
  await p.waitForSelector(".wcard--on");
  assert.match(await p.locator(".wcard--on").innerText(), /pi/);
}, { params: { welcome: "1", doctor: "backend" } });

for (const width of [400, 630]) {
  await test(`welcome: long unavailable agent reasons truncate and stay inside the panel at ${width}px`, async (p) => {
    await p.waitForFunction(() => {
      const s = window.__zmc.shadow;
      return s.querySelectorAll(".wrow").length >= 4 && !s.querySelector(".wrow--pending") && !s.querySelector(".sk");
    });
    await sim(p, () => {
      const reasons = {
        "claude-code": "请安装 Claude Code（https://claude.com/claude-code），然后运行一次 `claude` 以登录。",
        codex: "请安装 Codex（npm i -g @openai/codex），然后运行 `codex login`。",
        antigravity: "请安装 Antigravity CLI（agy），然后运行 `agy acp --login` 登录。",
        pi: "请安装 pi（npm i -g @earendil-works/pi-coding-agent）并配置服务商。",
        opencode: "请安装 OpenCode（npm i -g opencode-ai）。可用 `opencode auth login` 添加服务商，或直接使用它的免费模型。",
      };
      for (const st of window.__zmc.sim.statuses) {
        st.available = false;
        st.account = undefined;
        if (reasons[st.id]) st.reason = reasons[st.id];
      }
    });
    // A locator click can scroll a sticky button to its in-flow position in Chromium.
    // Click its visible centre so any scroll is caused by the panel itself.
    const recheck = await p.locator(".wfoot__acts .btn:has(svg)").boundingBox();
    assert.equal(await p.locator(".wel").evaluate((el) => el.scrollTop), 0, "welcome starts at the top");
    await p.mouse.click(recheck.x + recheck.width / 2, recheck.y + recheck.height / 2);
    await p.waitForFunction(() => {
      const s = window.__zmc.shadow;
      return [...s.querySelectorAll(".wcard__stl")].some((e) => e.textContent.includes("agy acp --login"))
        && s.querySelectorAll(".wrow").length >= 4 && !s.querySelector(".wrow--pending") && !s.querySelector(".sk");
    });
    await p.waitForTimeout(150);
    assert.deepEqual(await p.evaluate(OVERFLOW), []);
    const cards = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".wcard")].map((c) => {
      const cr = c.getBoundingClientRect();
      const st = c.querySelector(".wcard__st");
      const sr = st.getBoundingClientRect();
      const stl = c.querySelector(".wcard__stl");
      return {
        stVisible: sr.width > 0 && sr.height > 0,
        stInside: sr.left >= cr.left - 0.5 && sr.right <= cr.right + 0.5,
        stlCut: stl.scrollWidth > stl.clientWidth,
        stlInside: stl.getBoundingClientRect().right <= sr.right + 0.5,
      };
    }));
    assert.equal(cards.length, 6);
    for (const c of cards) {
      assert.equal(c.stVisible, true);
      assert.equal(c.stInside, true);
      assert.equal(c.stlInside, true);
    }
    assert.equal(cards.some((c) => c.stlCut), true, "long install instructions truncate cleanly inside .wcard__stl");
    assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".wel").scrollTop), 0);
    await p.locator(".wfoot__acts .lnk").click();
    await p.waitForSelector("section.sec");
    await p.keyboard.press("Escape");
    await p.waitForSelector(".wel");
    assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".wel").scrollTop), 0);
  }, { width, params: { welcome: "1", lang: "zh-CN", doctor: "many" } });
}

const look = (p) => p.evaluate(() => { const z = window.__zmc.shadow.querySelector(".zmc"); const cs = getComputedStyle(z); return { ...z.dataset, accent: cs.getPropertyValue("--accent").trim(), veil: cs.getPropertyValue("--bg-veil").trim(), img: cs.getPropertyValue("--bg-img").trim().slice(0, 30), fs4: cs.getPropertyValue("--fs-4").trim(), before: getComputedStyle(z, "::before").backgroundImage.slice(0, 40) }; });
const appearance = (p) => p.evaluate(() => JSON.parse(JSON.stringify(window.__zmc.host.getSettings().appearance)));

await test("appearance: glass, accent, background, size and density apply live and are saved", async (p) => {
  assert.deepEqual([(await look(p)).glass, (await look(p)).bg, (await look(p)).accent], ["on", "none", "#16181d"], "glass on, no background, mono by default");
  assert.equal(await p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelector(".zmc")).getPropertyValue("--link").trim()), "#2563c9", "links stay the calm blue by default");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".zmc").hasAttribute("data-accent")), false);
  await openSettings(p);
  const card = p.locator('section.sec[aria-label="Appearance"]');
  await card.getByRole("switch", { name: /Glass/ }).click();
  assert.equal((await look(p)).glass, "off");
  assert.equal((await appearance(p)).glass, false);
  await card.getByRole("radio", { name: "Blue" }).click();
  assert.equal((await look(p)).accent, "#2563c9", "the accent variable changes at once");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".zmc").getAttribute("data-accent")), "custom", "a chosen accent marks the root");
  assert.equal((await appearance(p)).accent, "#2563c9");
  // the custom colour: the native input, then the hex field it reveals
  await card.locator('input[type="color"]').fill("#8a2be2");
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.accent === "#8a2be2");
  assert.equal((await look(p)).accent, "#8a2be2");
  await card.getByRole("textbox", { name: "Accent colour as hex" }).fill("12a150");
  await card.getByRole("textbox", { name: "Accent colour as hex" }).press("Enter");
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.accent === "#12a150");
  await card.getByRole("textbox", { name: "Accent colour as hex" }).fill("nope");
  await card.getByRole("textbox", { name: "Accent colour as hex" }).press("Enter");
  await card.getByRole("alert").waitFor();
  assert.equal((await appearance(p)).accent, "#12a150", "a bad hex is refused, not saved");
  // the send button wears the accent, in readable text
  await card.getByRole("radio", { name: "Red" }).click();
  assert.equal((await appearance(p)).accent, "#cc2936", "our red is a chosen colour");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".zmc").getAttribute("data-accent")), "custom");
  await card.getByRole("radio", { name: "Mono" }).click();
  assert.equal((await appearance(p)).accent, "", "mono is the default");
  assert.equal(await p.evaluate(() => window.__zmc.shadow.querySelector(".zmc").hasAttribute("data-accent")), false, "mono: no data-accent");
  const layer = () => p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelector(".zmc"), "::before").display);
  assert.deepEqual([(await look(p)).bg, await layer()], ["none", "none"], "Plain by default: no glow, no backdrop");
  await card.getByRole("radio", { name: "Glow" }).click();
  assert.deepEqual([(await look(p)).bg, /radial-gradient/.test((await look(p)).before)], ["glow", true], "Glow is a choice");
  await card.getByRole("radio", { name: "Dawn" }).click();
  const l = await look(p);
  assert.deepEqual([l.bg, /gradient/.test(l.before)], ["dawn", true], "a preset paints the backdrop");
  await card.getByRole("radio", { name: "Large" }).click();
  assert.equal((await look(p)).fs4, "15.5px");
  await card.getByRole("radio", { name: "Compact" }).click();
  assert.equal((await look(p)).density, "compact");
  await p.getByRole("button", { name: "Back to the chat" }).click();
  await p.locator(".cin").fill("x");
  const send = await p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelector(".send")).backgroundColor);
  assert.equal(send, "rgb(22, 24, 29)", "Send is the accent, mono ink (flat, so no gem)");
  assert.deepEqual(await appearance(p), { glass: false, accent: "", background: "dawn", image: "", imageVisibility: 50, imageBlur: 0, textSize: "large", density: "compact" });
});

await test("appearance: a picture is chosen, the sliders preview while dragged and save on release, Remove clears it; cancel does nothing", async (p) => {
  await openSettings(p);
  const card = p.locator('section.sec[aria-label="Appearance"]');
  await sim(p, () => { window.__zmc.sim.pickImage = null; });
  await card.getByRole("button", { name: "Choose an image…" }).click();
  await p.waitForTimeout(100);
  assert.deepEqual([(await appearance(p)).image, (await look(p)).bg], ["", "none"], "cancelled: nothing changes");
  await sim(p, () => { window.__zmc.sim.pickImage = { name: "kyoto.jpg", dataUrl: "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'/%3E" }; });
  await card.getByRole("button", { name: "Choose an image…" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.background === "image");
  let l = await look(p);
  assert.deepEqual([l.bg, l.img.startsWith('url("data:image/svg'), l.veil], ["image", true, "65%"]);
  assert.equal((await appearance(p)).image, "kyoto.jpg");
  assert.ok(await card.getByRole("radio", { name: /Your picture \(kyoto\.jpg\)/ }).isVisible(), "the picture is a tile");
  // a drag: input events preview, nothing is saved until the change event
  await card.getByRole("slider", { name: "Picture visibility" }).evaluate((el) => { el.value = "100"; el.dispatchEvent(new Event("input", { bubbles: true })); });
  assert.equal((await look(p)).veil, "30%", "live while dragging");
  assert.equal((await appearance(p)).imageVisibility, 50, "not saved mid-drag");
  await card.getByRole("slider", { name: "Picture visibility" }).evaluate((el) => el.dispatchEvent(new Event("change", { bubbles: true })));
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.imageVisibility === 100);
  await card.getByRole("slider", { name: "Picture blur" }).fill("8");
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.imageBlur === 8);
  // a preset, then back to the picture without choosing it again
  await card.getByRole("radio", { name: "Mist" }).click();
  assert.equal((await look(p)).bg, "mist");
  await card.getByRole("radio", { name: /Your picture/ }).click();
  assert.equal((await look(p)).bg, "image");
  await card.getByRole("button", { name: "Remove the background picture" }).click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().appearance.image === "");
  l = await look(p);
  assert.deepEqual([l.bg, l.img, await sim(p, () => window.__zmc.sim.image)], ["none", "", null]);
  assert.equal(await card.getByRole("slider").count(), 0, "the picture's sliders go with it");
});

await test("appearance: a saved picture is read back when the panel opens", async (p) => {
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".zmc").dataset.bg === "image");
  assert.match((await look(p)).img, /^url\("data:image\/svg/);
}, { params: { look: JSON.stringify({ background: "image", image: "kyoto.jpg" }), image: "1" } });

await test("theme follows the host; close is an event for the glue", async (p) => {
  assert.equal(await p.locator(".zmc").getAttribute("data-theme"), "light");
  await sim(p, () => window.__zmc.sim.setTheme("dark"));
  assert.equal(await p.locator(".zmc").getAttribute("data-theme"), "dark");
  await p.locator('button[aria-label="Close the panel"]').click();
  assert.equal(await sim(p, () => document.getElementById("host").dataset.closed), "1");
});

await test("hostile markdown in a real answer: no script, no handlers, no foreign links or images, nothing runs", async (p) => {
  await sim(p, () => { window.__zmc.sim.speed = 0; });
  for (const src of XSS_CORPUS) {
    await sim(p, (s) => { window.__zmc.sim.nextAnswer = s; }, src);
    await send(p, "x");
    await p.waitForFunction((k) => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === k, XSS_CORPUS.indexOf(src) + 1);
  }
  await p.waitForTimeout(500); // lazy KaTeX
  const bad = await p.evaluate(() => {
    const out = [];
    const root = window.__zmc.shadow;
    for (const el of root.querySelectorAll(".md *")) {
      const tag = el.tagName.toLowerCase();
      if (el.closest(".cite, button.iconbtn")) continue; // our own icons
      if (["script", "iframe", "object", "embed", "style", "link", "meta", "base", "form", "input", "svg", "audio", "video"].includes(tag)) out.push(`<${tag}>`);
      for (const a of el.attributes) if (/^on/i.test(a.name)) out.push(`${tag}@${a.name}`);
      const href = el.getAttribute("href");
      if (href && !/^(https?|zotero):\/\//i.test(href)) out.push(`href=${href}`);
      if (tag === "img" && !/^data:image\/(png|jpeg);base64,/.test(el.getAttribute("src") || "")) out.push(`img src`);
      if (tag === "a" && el.target) out.push("target");
    }
    return [...new Set(out)].concat(window.__pwned ? ["__pwned ran"] : []);
  });
  assert.deepEqual(bad, []);
  // a click on every rendered link or citation must not navigate or run anything
  await p.evaluate(() => { for (const el of window.__zmc.shadow.querySelectorAll(".md a, .md .cite")) el.click(); });
  assert.equal(await p.evaluate(() => window.__pwned), undefined);
  assert.ok((await p.evaluate(() => location.href)).includes("index.html"));
});

await test("streaming patches only the last message; earlier ones are never touched", async (p) => {
  await send(p, "compare");
  await done(p);
  await sim(p, () => { window.__zmc.sim.speed = 3; });
  await send(p, "compare again");
  await p.waitForSelector(".msg--assistant[data-state='running']");
  await p.evaluate(() => {
    const inner = window.__zmc.shadow.querySelector(".feed__inner");
    window.__muts = [];
    new MutationObserver((l) => { for (const m of l) window.__muts.push(m.target.closest?.(".msg") ? [...inner.children].indexOf(m.target.closest(".msg")) : -1); }).observe(inner, { subtree: true, childList: true, characterData: true, attributes: true });
  });
  await done(p);
  const idx = await p.evaluate(() => [...new Set(window.__muts)]);
  const kids = await p.evaluate(() => window.__zmc.shadow.querySelector(".feed__inner").children.length);
  const last = kids - 2; // the pending line follows the last message
  assert.ok(idx.every((i) => i === last || i === -1 || i === last - 0), `mutated message indexes: ${idx}`);
});

await test("a 400-turn chat opens fast and a streamed token stays cheap; the jump pill appears and works", async (p) => {
  await p.locator('button[aria-label="History"]').click();
  const t0 = Date.now();
  await p.locator(".hrow__main", { hasText: "Long literature" }).click();
  await p.waitForSelector(".msg--assistant");
  const open = Date.now() - t0;
  console.log(`  opened 400 turns in ${open} ms`);
  assert.ok(open < 4000, `open ${open} ms`);
  await p.waitForTimeout(300);
  assert.equal(await p.locator(".jump").isVisible(), false, "at the bottom after opening");
  await sim(p, () => { window.__zmc.sim.speed = 2; });
  await send(p, "compare");
  await p.waitForSelector(".md--streaming");
  await p.mouse.move(200, 300);
  for (let i = 0; i < 6; i++) await p.mouse.wheel(0, -20000); // a reader scrolls up, as a person does
  await p.waitForSelector(".jump");
  const stats = await p.evaluate(async () => {
    const feed = window.__zmc.shadow.querySelector(".feed");
    const frames = []; let last = performance.now(); const end = last + 800;
    await new Promise((res) => { const f = (t) => { frames.push(t - last); last = t; if (t < end) requestAnimationFrame(f); else res(); }; requestAnimationFrame(f); });
    frames.sort((a, b) => a - b);
    return { median: frames[Math.floor(frames.length / 2)], worst: frames.at(-1), away: feed.scrollHeight - feed.scrollTop - feed.clientHeight };
  });
  console.log(`  frame median ${stats.median.toFixed(1)} ms, worst ${stats.worst.toFixed(1)} ms while streaming into 400 turns`);
  assert.ok(stats.median < 34);
  assert.ok(stats.away > 2000, `a reader scrolled up is not yanked down (${stats.away}px from the bottom)`);
  await p.locator(".jump").click();
  await p.waitForFunction(() => { const f = window.__zmc.shadow.querySelector(".feed"); return f.scrollHeight - f.scrollTop - f.clientHeight < 60; });
}, { params: { stress: 1, speed: 0 }, height: 760 });

// ───────────── diagrams (```svg blocks) ─────────────

const dgFill = (sel, prop) => (p) => p.evaluate(([s, pr]) => getComputedStyle(window.__zmc.shadow.querySelector(s))[pr], [sel, prop]);
const barOpacity = (p, i = 0) => p.evaluate((k) => getComputedStyle(window.__zmc.shadow.querySelectorAll(".dg__bar")[k]).opacity, i);

const shadowText = (p, sel) => p.evaluate((q) => [...window.__zmc.shadow.querySelectorAll(q)].map((e) => e.textContent), sel);

await test("callouts: numbered across the chat, a \\ref links to its card and flashes it, an unknown label says so", async (p) => {
  await sim(p, () => { window.__zmc.sim.nextAnswer = "> [!definition] Metric\n> $d$ is a metric.\n\n\\begin{theorem}[Banach]\\label{thm:a}\nA fixed point exists.\n\\end{theorem}\n\n> [!tip]\n> unnumbered"; });
  await send(p, "one");
  await done(p);
  await sim(p, () => { window.__zmc.sim.nextAnswer = "Using \\ref{thm:a}, and \\ref{def:none}.\n\n> [!lemma] L\n> body"; });
  await send(p, "two");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length >= 2);
  assert.deepEqual(await shadowText(p, ".cb__num"), [" 1", " 2", " 3"]);
  assert.deepEqual(await shadowText(p, ".cbref"), ["Theorem 2", "def:none"]);
  assert.equal(await p.locator(".cbref--missing").count(), 1);
  await p.locator(".cbref").first().click();
  assert.equal(await p.locator('.cb--thm.cb--flash').count(), 1);
  assert.deepEqual(await sim(p, () => window.__zmc.shadow.querySelector(".cb--def").getAttribute("data-kind")), "definition");
});

await test("callouts: a card streams in as a card, never as raw markup", async (p) => {
  await sim(p, () => { window.__zmc.sim.nextAnswer = "Here:\n\n\\begin{definition}[Metric space]\\label{def:m}\nA set with a map $d$ such that $d(x,y) = 0$ iff $x = y$, see \\ref{def:m}.\n\\end{definition}\n\n> [!theorem] Banach\n> Every contraction has a fixed point.\n\nDone."; });
  await send(p, "stream it");
  await p.waitForSelector(".md--streaming .cb", { timeout: 8000 });
  for (let i = 0; i < 12 && await p.locator(".md--streaming").count(); i++) {
    const t = (await shadowText(p, ".md")).join(" ");
    assert.ok(!/\\begin|\\end|\[!|\\ref|\\label/.test(t), t);
    await p.waitForTimeout(60);
  }
  await done(p);
  assert.equal(await p.locator(".cb").count(), 2);
}, { params: { speed: 40 } });

await test("diagrams render as themed figures; the toolbar shows on hover and focus; Source toggles; Save calls the host", async (p) => {
  await send(p, "draw it");
  await done(p);
  assert.equal(await p.locator(".dg .dg__fig svg").count(), 3);
  assert.equal(await p.locator(".dg--pending").count(), 0);
  assert.deepEqual(await p.locator(".dg__fig svg").evaluateAll((a) => a.map((s) => [s.getAttribute("role"), s.getAttribute("aria-label")])), [
    ["img", "From question to cited answer"], ["img", "Designs by control and external validity"], ["img", "Instrument, treatment, outcome"]]);
  // palette names became the panel's colours: the accent box is drawn in the accent, nothing fell back to black
  const accent = await p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelector(".dg")).getPropertyValue("--dg-accent").trim());
  const rect = await p.evaluate(() => { const r = window.__zmc.shadow.querySelectorAll(".dg__fig svg")[0].querySelectorAll("rect")[1]; const c = getComputedStyle(r); return [c.stroke, c.fill]; });
  const asRgb = await p.evaluate((c) => { const d = document.createElement("i"); d.style.color = c; document.body.append(d); const v = getComputedStyle(d).color; d.remove(); return v; }, accent);
  assert.equal(rect[0], asRgb);
  assert.notEqual(rect[1], "rgb(0, 0, 0)");
  // the toolbar: hidden at rest, shown on hover, and on keyboard focus
  await p.mouse.move(5, 5);
  await p.waitForTimeout(250);
  assert.equal(await barOpacity(p), "0");
  await p.locator(".dg").first().hover();
  await p.waitForTimeout(250);
  assert.equal(await barOpacity(p), "1");
  await p.mouse.move(5, 5);
  await p.locator(".dg").nth(1).locator("button").first().focus();
  await p.waitForTimeout(250);
  assert.equal(await barOpacity(p, 1), "1");
  // Source shows the raw SVG as a code block, and hides it again
  const src = p.locator(".dg").first().locator('button[aria-label="Show the SVG source"]');
  await p.locator(".dg").first().hover();
  await src.click();
  assert.match(await p.locator(".dg").first().locator(".dg__src .code").innerText(), /<svg viewBox="0 0 360 132"/);
  assert.equal(await src.getAttribute("aria-pressed"), "true");
  await src.click();
  assert.equal(await p.locator(".dg__src").count(), 0);
  // Save as PNG / SVG hand the host a real file
  await p.locator(".dg").first().locator('button[aria-label="Save as PNG"]').click();
  await p.locator(".dg").first().locator('button[aria-label="Save as SVG"]').click();
  await p.waitForFunction(() => window.__zmc.sim.saved.length === 2);
  const saved = await sim(p, () => window.__zmc.sim.saved);
  saved.sort((a, b) => a.name.localeCompare(b.name)); // the PNG takes longer to make
  assert.deepEqual(saved.map((x) => [x.name, x.mime]), [["from-question-to-cited-answer.png", "image/png"], ["from-question-to-cited-answer.svg", "image/svg+xml"]]);
  assert.equal(saved[0].head, "89504e470d0a1a0a", "a PNG signature");
  assert.ok(saved[0].size > 20000, `a large PNG (${saved[0].size} bytes)`);
  assert.match(saved[1].head, /^<\?xml[^]*<svg [^>]*xmlns="http:\/\/www.w3.org\/2000\/svg"/);
  assert.ok(!saved[1].head.includes("var("));
  await p.locator(".dg").first().locator('button[aria-label="Copy as an image"]').click(); // must not throw, whatever the clipboard allows
  await p.waitForTimeout(300);
});

await test("a diagram streams as a quiet placeholder, never half drawn", async (p) => {
  await sim(p, () => { window.__zmc.sim.speed = 4; });
  await send(p, "draw it");
  await p.waitForSelector(".dg--pending", { timeout: 8000 });
  assert.match(await p.locator(".dg--pending").first().innerText(), /Drawing/);
  // whatever is drawn while streaming is a whole diagram (its title is there)
  for (const label of await p.locator(".dg__fig svg").evaluateAll((a) => a.map((s) => s.getAttribute("aria-label")))) assert.ok(label && label !== "Diagram", label);
  await done(p);
  assert.equal(await p.locator(".dg--pending").count(), 0);
  assert.equal(await p.locator(".dg__fig svg").count(), 3);
});

await test("mermaid blocks render as figures (flowchart, sequence), stream as a placeholder, show their source; another type stays code", async (p) => {
  await sim(p, () => { window.__zmc.sim.speed = 6; });
  await send(p, "mermaid please");
  await p.waitForSelector(".dg--pending", { timeout: 8000 });
  await done(p);
  assert.equal(await p.locator(".dg--pending").count(), 0);
  assert.equal(await p.locator(".dg .dg__fig svg").count(), 2);
  const texts = await p.locator(".dg__fig svg").evaluateAll((a) => a.map((s) => s.textContent));
  assert.match(texts[0], /Research question[^]*Enough papers/);
  assert.match(texts[1], /You[^]*Panel[^]*Agent/);
  // colours are the theme's: nothing black, the styled node in the accent
  const strokes = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".dg__fig svg rect")].map((r) => getComputedStyle(r).stroke));
  assert.ok(strokes.length && strokes.every((c) => c !== "rgb(0, 0, 0)"), strokes.join(","));
  // the pie chart is not drawn: it shows as a mermaid code block
  assert.equal(await p.locator(".msg--assistant .code").count(), 1);
  assert.match(await p.locator(".msg--assistant .code").innerText(), /pie title Sources/);
  const src = p.locator(".dg").first().locator('button[aria-label="Show the Mermaid source"]');
  await p.locator(".dg").first().hover();
  await src.click();
  assert.match(await p.locator(".dg").first().locator(".dg__src .code").innerText(), /flowchart TD[^]*Research question/);
  await p.locator(".dg").first().locator('button[aria-label="Save as SVG"]').click();
  await p.waitForFunction(() => window.__zmc.sim.saved.length === 1);
  assert.match((await sim(p, () => window.__zmc.sim.saved))[0].head, /^<\?xml[^]*<svg /);
  assert.deepEqual(p.errors, []);
});

await test("a hostile diagram is neutralised: no script runs, nothing external, only the drawing", async (p) => {
  await sim(p, (t) => { window.__zmc.sim.nextAnswer = "```svg\n" + t + "\n```"; }, HOSTILE);
  await send(p, "anything");
  await done(p);
  await p.locator(".dg__fig svg circle").click({ force: true });
  await p.waitForTimeout(200);
  assert.equal(await p.evaluate(() => window.__pwned), undefined);
  const r = await p.evaluate(() => {
    const svg = window.__zmc.shadow.querySelector(".dg__fig svg");
    const els = [svg, ...svg.querySelectorAll("*")];
    return { tags: [...new Set(els.map((e) => e.localName))].sort(), attrs: els.flatMap((e) => [...e.attributes].map((a) => `${a.name}=${a.value}`)) };
  });
  assert.deepEqual(r.tags, ["circle", "rect", "svg", "text"]);
  for (const a of r.attrs) assert.ok(!/^on|^class=|javascript:|https?:|evil/i.test(a), a);
});

await test("an invalid diagram is shown as its code; dark theme recolours a drawing", async (p) => {
  await sim(p, () => { window.__zmc.sim.nextAnswer = "```svg\n<div>not a drawing</div>\n```"; });
  await send(p, "one");
  await done(p);
  assert.equal(await p.locator(".dg").count(), 0);
  assert.equal(await p.locator(".code .code__lang").innerText(), "svg");
  await send(p, "draw it");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".dg__fig svg").length === 3, null, { timeout: 8000 });
  const stroke = dgFill(".dg__fig svg rect:nth-of-type(2)", "stroke");
  const light = await stroke(p);
  await sim(p, () => window.__zmc.sim.setTheme("dark"));
  await p.waitForTimeout(100);
  const dark = await stroke(p);
  assert.notEqual(light, dark);
  const want = await p.evaluate(() => { const e = window.__zmc.shadow.querySelector(".dg"); const d = document.createElement("i"); d.style.color = getComputedStyle(e).getPropertyValue("--dg-accent"); e.append(d); const c = getComputedStyle(d).color; d.remove(); return c; });
  assert.equal(dark, want, "the dark theme's accent");
});

await test("diagram accent is blue unless the user chose an accent; the toolbar sits above the drawing", async (p) => {
  await send(p, "draw it");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".dg__fig svg").length === 3, null, { timeout: 8000 });
  const stroke = () => p.evaluate(() => getComputedStyle(window.__zmc.shadow.querySelectorAll(".dg__fig svg")[0].querySelectorAll("rect")[1]).stroke);
  assert.equal(await stroke(), "rgb(59, 91, 219)", "the calm default blue");
  // the appearance contract: data-accent="custom" and --accent on the root when (and only when) the user picked one
  await p.evaluate(() => { const z = window.__zmc.shadow.querySelector(".zmc"); z.dataset.accent = "custom"; z.style.setProperty("--accent", "#c2410c"); z.style.setProperty("--accent-l", "#c2410c"); });
  assert.equal(await stroke(), "rgb(194, 65, 12)");
  await p.locator(".dg").first().hover();
  await p.locator(".dg").first().locator('button[aria-label="Save as SVG"]').click();
  await p.waitForFunction(() => window.__zmc.sim.saved.length === 1);
  const svgFile = await sim(p, () => window.__zmc.sim.saved[0].head);
  assert.ok(!svgFile.includes("#3b5bdb"), "the export follows the custom accent too");
  await p.evaluate(() => { const z = window.__zmc.shadow.querySelector(".zmc"); delete z.dataset.accent; });
  assert.equal(await stroke(), "rgb(59, 91, 219)");
  // the toolbar never covers the drawing, and showing it moves nothing
  const box = () => p.evaluate(() => { const c = window.__zmc.shadow.querySelectorAll(".dg")[1]; const top = c.getBoundingClientRect().top; const r = (s) => c.querySelector(s).getBoundingClientRect(); return { bar: r(".dg__bar").bottom - top, fig: r(".dg__fig svg").top - top }; });
  await p.mouse.move(5, 5); await p.waitForTimeout(200);
  const rest = await box();
  await p.locator(".dg").nth(1).hover(); await p.waitForTimeout(200);
  const hover = await box();
  assert.ok(hover.bar <= hover.fig, `toolbar above the drawing: ${JSON.stringify(hover)}`);
  assert.equal(rest.fig, hover.fig, "nothing jumps when the toolbar shows");
});

await test("at 300px a drawing keeps its labels readable and scrolls sideways, with a soft edge", async (p) => {
  await send(p, "draw it");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".dg__fig svg").length === 3, null, { timeout: 8000 });
  await p.waitForTimeout(200);
  const g = await p.evaluate(() => { const w = window.__zmc.shadow.querySelector(".dg__fig"); const s = w.querySelector("svg"); return { scale: s.getBoundingClientRect().width / 360, scrolls: w.scrollWidth > w.clientWidth, fade: w.dataset.fade, bar: getComputedStyle(window.__zmc.shadow.querySelector(".dg__bar")).opacity }; });
  assert.ok(g.scale >= 0.89, `scale ${g.scale}`);
  assert.deepEqual([g.scrolls, g.fade, g.bar], [true, "r", "1"], "scrolls, fades on the right, toolbar always shown when narrow");
  await p.evaluate(() => { const w = window.__zmc.shadow.querySelector(".dg__fig"); w.scrollLeft = w.scrollWidth; });
  await p.waitForFunction(() => window.__zmc.shadow.querySelector(".dg__fig").dataset.fade === "l");
}, { width: 300 });

await test("save as note: the answer goes to the host with its question as the title and a PNG per drawing; the line confirms, Open selects it, a failure says why", async (p) => {
  await send(p, "draw it");
  await done(p);
  const answer = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".msg--assistant .md")].map((m) => m.textContent).join(""));
  assert.ok(answer.length > 0);
  await p.locator('button[aria-label="Save as a Zotero note"]').click();
  await p.waitForSelector(".foot .noteline .lnk");
  const notes = await sim(p, () => window.__zmc.sim.notes);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].title, "draw it");
  assert.match(notes[0].markdown, /^I'll look for related research[\s\S]*```svg\n<svg/);
  assert.equal(notes[0].images.length, 3, "one image per drawing");
  assert.ok(notes[0].images.every((i) => i && i.png && i.size > 2000 && i.width > 100 && i.width <= 640 && i.height > 20), JSON.stringify(notes[0].images));
  assert.equal(await p.locator(".foot .noteline").getAttribute("role"), "status");
  assert.match(await p.locator(".foot .noteline").innerText(), /Saved to note\s*Open/);
  await p.locator(".foot .noteline .lnk").click();
  assert.equal((await sim(p, () => window.__zmc.sim.opened)).at(-1), "zotero://select/library/items/NOTE0001");
  await sim(p, () => { window.__zmc.sim.noteFails = "this library is read-only"; });
  await p.locator('button[aria-label="Save as a Zotero note"]').click();
  await p.waitForSelector(".foot .noteline--err");
  assert.equal(await p.locator(".foot .noteline").count(), 1, "the error replaces the confirmation");
  assert.equal(await p.locator(".foot .noteline--err").innerText(), "Couldn't save the note: this library is read-only");
  // an answer without drawings: no images, and diagram.ts is not needed for it
  await sim(p, () => { window.__zmc.sim.noteFails = null; window.__zmc.sim.nextAnswer = "Plain **answer** with $x^2$."; });
  await send(p, "plain");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === 2);
  await p.locator('button[aria-label="Save as a Zotero note"]').last().click();
  await p.waitForFunction(() => window.__zmc.sim.notes.length === 2);
  assert.deepEqual(await sim(p, () => window.__zmc.sim.notes[1]), { title: "plain", markdown: "Plain **answer** with $x^2$.", images: [] });
});

await test("a diagram's Add to a note saves that drawing alone, titled, with its PNG; the card says so", async (p) => {
  await send(p, "draw it");
  await done(p);
  const card = p.locator(".dg").nth(1);
  await card.hover();
  await card.locator('button[aria-label="Add to a note"]').click();
  await card.locator(".noteline").waitFor();
  const n = (await sim(p, () => window.__zmc.sim.notes))[0];
  assert.equal(n.title, "Designs by control and external validity");
  assert.match(n.markdown, /^```svg\n<svg[\s\S]*<\/svg>\n```$/);
  assert.equal(n.images.length, 1);
  assert.ok(n.images[0].png && n.images[0].width === 360, JSON.stringify(n.images));
  assert.equal(await p.locator(".dg .noteline").count(), 1, "only that card shows the line");
  await card.locator(".noteline .lnk").click();
  assert.equal((await sim(p, () => window.__zmc.sim.opened)).at(-1), "zotero://select/library/items/NOTE0001");
});

await test("explain better: only on the last finished answer; it asks again, intuition first, with the same context", async (p) => {
  await send(p, "compare");
  await done(p);
  assert.equal(await p.locator('button[aria-label="Explain it better"]').count(), 1);
  await p.locator('button[aria-label="Explain it better"]').click();
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll('.msg--assistant[data-state="end_turn"]').length === 2);
  const last = (await sim(p, () => window.__zmc.sim.prompts)).at(-1).text;
  assert.match(last, /<zotero-context>[\s\S]*<\/zotero-context>\n\nExplain that again from the intuition first, with a tiny example, then the details, in the language of your last answer\.$/);
  assert.equal(await p.locator(".ubub__text").last().innerText(), "Explain that again from the intuition first, with a tiny example, then the details, in the language of your last answer.");
  assert.equal(await p.locator('button[aria-label="Explain it better"]').count(), 1, "the earlier answer lost it");
  assert.equal(await p.locator('.msg--assistant').last().locator('button[aria-label="Explain it better"]').count(), 1);
});

const WIDE_MATH = String.raw`$$\hat{\tau} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{T_i Y_i}{e(X_i)} - \frac{(1-T_i)Y_i}{1-e(X_i)}\right)$$

$$\mathcal{L}(\theta) = \sum_{i=1}^{n} \log p_\theta(y_i \mid x_i) + \lambda_1 \lVert \theta \rVert_1 + \lambda_2 \lVert \theta \rVert_2^2 + \sum_{j=1}^{m} \mu_j \, g_j(\theta) + \sum_{k=1}^{K} \nu_k h_k(\theta) + \gamma \, \mathrm{KL}\left(q_\phi(z \mid x) \,\Vert\, p(z)\right)$$

$$E = mc^2$$`;

await test("display math: Copy TeX copies the source; a wide formula shrinks to 72% at most, then scrolls with a soft edge, never clipped", async (p) => {
  await p.evaluate(() => { window.__copied = []; Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t) => { window.__copied.push(t); } }, configurable: true }); });
  await sim(p, (t) => { window.__zmc.sim.nextAnswer = t; }, WIDE_MATH);
  await send(p, "x");
  await done(p);
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".math--raw"));
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".math--display")[1]?.style.fontSize === "72%");
  const g = await p.evaluate(() => [...window.__zmc.shadow.querySelectorAll(".math--display")].map((m) => ({ fs: m.style.fontSize, over: m.scrollWidth > m.clientWidth + 1, fade: m.dataset.fade ?? "", left: Math.round(m.firstElementChild.getBoundingClientRect().left - m.getBoundingClientRect().left) })));
  assert.deepEqual(g.map((x) => [x.over, x.fade, x.left]), [[false, "", 0], [true, "r", 0], [false, "", 0]], JSON.stringify(g));
  assert.equal(g[1].fs, "72%", "shrunk to the floor before scrolling");
  assert.ok(g[0].fs === "" || parseInt(g[0].fs) >= 72, "a formula that nearly fits is only made a little smaller");
  assert.equal(g[2].fs, "", "a short formula keeps its size");
  await p.evaluate(() => { const m = window.__zmc.shadow.querySelectorAll(".math--display")[1]; m.scrollLeft = m.scrollWidth; });
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".math--display")[1].dataset.fade === "l");
  // Copy TeX: hidden until hover, then the original source
  const btn = p.locator('.mathblock button[aria-label="Copy TeX"]').nth(2);
  assert.equal(await btn.evaluate((b) => getComputedStyle(b).opacity), "0");
  await p.locator(".mathblock").nth(2).hover();
  await p.waitForFunction(() => getComputedStyle(window.__zmc.shadow.querySelectorAll(".math__copy")[2]).opacity === "1");
  await btn.click();
  assert.deepEqual(await p.evaluate(() => window.__copied), ["E = mc^2"]);
  // wider panel: the same formula needs less shrinking, and is re-fitted on resize
  await p.setViewportSize({ width: 700, height: 760 });
  await p.waitForFunction(() => { const m = window.__zmc.shadow.querySelectorAll(".math--display")[1]; return m.style.fontSize !== "72%" || m.scrollWidth <= m.clientWidth + 1; });
}, { width: 320 });

await test("chat zoom: Ctrl+wheel scales messages and math, preserving the reading block and controls", async (p) => {
  const lines = Array.from({ length: 40 }, (_, i) => "Paragraph " + i + " on the same topic, with some extra words that wrap.");
  await sim(p, (s) => { window.__zmc.sim.nextAnswer = s; }, lines.join("\n\n") + "\n\n" + WIDE_MATH);
  await send(p, "Question");
  await done(p);
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".math--display math").length === 3);
  const metrics = () => p.evaluate(() => {
    const root = window.__zmc.shadow, q = s => root.querySelector(s), feed = q(".feed");
    const size = s => parseFloat(getComputedStyle(q(s)).fontSize);
    return {
      body: size(".md p"), question: size(".ubub__text"), math: size(".math--display math"),
      ui: [size(".cin"), size(".tabs__label"), q(".hd").offsetHeight, q(".send").offsetWidth],
      zoom: window.__zmc.host.getSettings().appearance.chatZoom,
      anchor: root.querySelectorAll(".md p")[15].getBoundingClientRect().top - feed.getBoundingClientRect().top,
      bottom: feed.scrollHeight - feed.scrollTop - feed.clientHeight,
    };
  });
  const wheel = (sel, deltaY, ctrlKey = true, count = 1) => p.locator(sel).first().evaluate((el, args) => {
    let prevented = false;
    for (let i = 0; i < args.count; i++) {
      const event = new WheelEvent("wheel", { ...args, deltaMode: 1, bubbles: true, cancelable: true });
      el.dispatchEvent(event);
      prevented = event.defaultPrevented;
    }
    return prevented;
  }, { deltaY, ctrlKey, count });
  const initial = await metrics();
  assert.equal(await wheel(".cin", -3), false);
  assert.equal(await wheel(".md p", 3, false), false);
  assert.equal(await wheel(".math--display math", -3), true);
  await p.waitForTimeout(100);
  const larger = await metrics();
  assert.equal(larger.zoom, 110);
  assert.deepEqual(larger.ui, initial.ui);
  assert.ok(larger.body > initial.body && larger.math > initial.math && larger.question > initial.question);
  assert.ok(larger.bottom <= 2);
  await p.locator(".md p").nth(15).evaluate(el => el.scrollIntoView({ block: "start" }));
  await p.waitForTimeout(130);
  const before = await metrics();
  assert.equal(await wheel(".md p", -3, true, 12), true);
  await p.waitForTimeout(130);
  const zoomed = await metrics();
  assert.equal(zoomed.zoom, 200);
  assert.ok(Math.abs(zoomed.anchor - before.anchor) < 2, JSON.stringify({ before, zoomed }));
  assert.deepEqual(zoomed.ui, initial.ui);
  await p.locator(".feed-zoom").click();
  assert.equal((await metrics()).zoom, 100);
  assert.equal(await wheel(".feed", 3, true, 6), true);
  assert.equal((await metrics()).zoom, 70);
  await p.locator(".cin").press("Control+0");
  assert.equal((await metrics()).body, initial.body);
}, { width: 350, height: 610 });

await test("chat zoom: numbered lists reserve enough space for markers in a narrow panel", async (p) => {
  await sim(p, text => { window.__zmc.sim.nextAnswer = text; }, [
    "1. A long sentence that wraps onto the next line in a narrow panel.", "2. Two", "3. Three",
    "", "Next", "", "9. Nine", "10. Ten",
    "", "Nested", "", "99. Last two-digit item", "100. Three digits", "     1. Inside",
    "", "Large start", "", "999999. Before", "1000000. After",
    "", "- Bullet", "- [x] Task",
  ].join("\n"));
  await send(p, "Show numbered steps");
  await done(p);
  await p.waitForSelector(".md ol");
  for (const [steps, zoom] of [[0, 100], [10, 200], [-13, 70]]) {
    const result = await p.locator(".feed").evaluate((feed, steps) => {
      for (let i = 0; i < Math.abs(steps); i++) {
        feed.dispatchEvent(new WheelEvent("wheel", { ctrlKey: true, deltaMode: 1, deltaY: steps > 0 ? -3 : 3, bubbles: true, cancelable: true }));
      }
      const ctx = document.createElement("canvas").getContext("2d");
      const lists = Array.from(feed.querySelectorAll(".md ol"), ol => {
        const li = ol.lastElementChild, font = getComputedStyle(li, "::marker");
        ctx.font = font.fontSize + " " + font.fontFamily;
        const last = ol.start + ol.childElementCount - 1;
        const space = li.getBoundingClientRect().left - ol.getBoundingClientRect().left;
        return { last, space, need: ctx.measureText(last + ". ").width };
      });
      return { lists, overflow: feed.scrollWidth - feed.clientWidth, zoom: window.__zmc.host.getSettings().appearance.chatZoom };
    }, steps);
    assert.equal(result.zoom, zoom);
    assert.equal(result.overflow, 0);
    assert.deepEqual(result.lists.map(l => l.last), [3, 10, 100, 1, 1000000]);
    for (const { last, space, need } of result.lists) {
      assert.ok(space >= need, `marker ${last} at ${result.zoom}% needs ${need}px, got ${space}px`);
    }
    assert.equal(result.lists[3].space, result.lists[0].space, "nested list uses its own numbering");
  }
}, { width: 320, height: 610 });

await test("chat zoom: on a wide panel the conversation expands up to the available space", async (p) => {
  await sim(p, text => { window.__zmc.sim.nextAnswer = text; }, "Matrix rank and null space.\n\n" + WIDE_MATH);
  await send(p, "Explain the relationship between the column space and the null space. ".repeat(4));
  await done(p);
  await p.waitForSelector(".math--display math");
  const measure = async (steps = 0) => {
    await p.locator(".feed").evaluate((el, steps) => {
      for (let i = 0; i < steps; i++) {
        el.dispatchEvent(new WheelEvent("wheel", { ctrlKey: true, deltaMode: 1, deltaY: -3, bubbles: true, cancelable: true }));
      }
    }, steps);
    await p.waitForTimeout(300);
    return p.evaluate(() => {
      const q = s => window.__zmc.shadow.querySelector(s), feed = q(".feed");
      const width = s => q(s).getBoundingClientRect().width;
      return {
        column: width(".feed__inner"), text: width(".md p"), formula: width(".math--display"),
        bubble: width(".ubub"), composer: width(".composer"), toolbar: width(".hd"),
        alignment: q(".composer").getBoundingClientRect().left - q(".md p").getBoundingClientRect().left,
        inputFont: getComputedStyle(q(".cin")).fontSize, button: width(".send"),
        available: feed.clientWidth, overflow: feed.scrollWidth - feed.clientWidth,
      };
    });
  };
  const normal = await measure(), larger = await measure(5), full = await measure(5);
  assert.ok(Math.abs(larger.column - 1.5 * normal.column) < 1);
  assert.ok(larger.bubble > normal.bubble && larger.text > normal.text && larger.formula > normal.formula);
  assert.ok(Math.abs(full.column - full.available) < 1);
  for (const m of [normal, larger, full]) {
    assert.equal(m.overflow, 0);
    assert.ok(Math.abs(m.composer - m.text) < 1 && Math.abs(m.alignment) < 1);
    assert.equal(m.inputFont, normal.inputFont);
    assert.equal(m.button, normal.button);
    assert.equal(m.toolbar, normal.toolbar);
  }
  await p.locator(".cin").press("Control+0");
  assert.deepEqual(await measure(), normal);
}, { width: 1350, height: 850 });

await test("streaming: never a half-written formula, math fence or table header as raw text; finished blocks are never rebuilt", async (p) => {
  const fence = "```";
  const ans = String.raw`Intro paragraph that stays put.

$$\hat{\tau} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{T_i Y_i}{e(X_i)}\right)$$

The gap is $\Delta = \ln(1.5)$ and the cost is $5 or $10 today.

$$
\begin{pmatrix}1&1\\1&0\end{pmatrix}
=
\begin{pmatrix}1&0\\0&0\end{pmatrix}
+
\begin{pmatrix}0&1\\1&0\end{pmatrix}
$$

| Study | Ratio |
|---|---:|
| Pager | 1.44 |

Inline display \[x^2 + y^2\] here and \(a+b\) there.

${fence}math
\int_0^1 x\,dx
${fence}

Done.`;
  await p.evaluate(() => {
    window.__seen = new Set(); window.__first = null; window.__stop = false;
    const tick = () => {
      const md = window.__zmc.shadow.querySelector(".msg--assistant .md");
      if (!md) return;
      if (md.children.length > 2) window.__first ??= md.querySelector("p");
      const raws = [...md.querySelectorAll(".math--raw")];
      const clone = md.cloneNode(true);
      [...clone.querySelectorAll(".math--raw")].forEach((e, k) => { if (getComputedStyle(raws[k]).opacity === "0") e.remove(); });
      clone.querySelectorAll(".math:not(.math--raw), .code").forEach((e) => e.remove());
      for (const bad of ["$$", "\\frac", "\\[", "\\(", "\\Delta", "\\int", "| Study", "|---"]) if (clone.textContent.includes(bad)) window.__seen.add(bad);
      if (md.querySelector(".math--error")) window.__seen.add("a formula error");
    };
    new MutationObserver(tick).observe(window.__zmc.shadow.querySelector(".feed__inner"), { subtree: true, childList: true, characterData: true });
  });
  await sim(p, (t) => { window.__zmc.sim.nextAnswer = t; window.__zmc.sim.speed = 4; }, ans);
  await send(p, "x");
  await done(p);
  const r = await p.evaluate(() => ({ seen: [...window.__seen], kept: !!window.__first && window.__first === window.__zmc.shadow.querySelector(".msg--assistant .md p") }));
  assert.deepEqual(r, { seen: [], kept: true });
  assert.equal(await p.locator(".msg--assistant .math--display").count(), 4, "two $$ blocks, \\[ \\] and the math fence");
  assert.equal(await p.locator(".msg--assistant .md h1").count(), 0, "a matrix operator is not a Setext heading");
  assert.equal(await p.locator(".msg--assistant .math--display mtable").count(), 3, "each matrix keeps its rows");
  assert.equal(await p.locator(".msg--assistant table").count(), 1);
  assert.match(await p.locator(".msg--assistant .md").innerText(), /cost is \$5 or \$10 today/, "money stays text");
});

await test("the formatting subset renders (underline, strike, sub/sup, Zotero's colours) and goes to a note as written; anything else stays inert", async (p) => {
  const ans = 'Water is H<sub>2</sub>O and E = mc<sup>2</sup>; <u>underlined</u>, <s>struck</s>, <mark>marked</mark>, <span style="color: red">red text</span>, <span style="background-color: green">green highlight</span>, <span style="color: url(https://evil.example/x)" onclick="window.__pwned=1">plain</span>, <font color="red">font</font>.';
  await sim(p, (t) => { window.__zmc.sim.nextAnswer = t; }, ans);
  await send(p, "x");
  await done(p);
  const g = await p.evaluate(() => {
    const md = window.__zmc.shadow.querySelector(".msg--assistant .md");
    const cs = (sel) => { const e = md.querySelector(sel); return e ? getComputedStyle(e) : null; };
    const spans = [...md.querySelectorAll("span[style]")].map((e) => e.getAttribute("style"));
    return { sub: !!md.querySelector("sub"), sup: !!md.querySelector("sup"), u: cs("u")?.textDecorationLine, del: !!md.querySelector("del"), spans, handlers: md.querySelectorAll("[onclick]").length, text: md.textContent };
  });
  assert.deepEqual([g.sub, g.sup, g.u, g.del, g.handlers], [true, true, "underline", true, 0]);
  assert.deepEqual(g.spans, ["background-color: rgba(255, 212, 0, 0.5);", "color: rgb(255, 32, 32);", "background-color: rgba(95, 178, 54, 0.5);"].map((x) => x), JSON.stringify(g.spans));
  assert.match(g.text, /plain, <font color="red">font<\/font>\.$/, "an unknown tag stays text; a disallowed colour leaves just the words");
  await p.locator('button[aria-label="Save as a Zotero note"]').click();
  await p.waitForFunction(() => window.__zmc.sim.notes.length === 1);
  assert.equal((await sim(p, () => window.__zmc.sim.notes[0])).markdown, ans, "the note gets the answer as written; the host converts it");
});


// ───────────── skills and prompts ─────────────
/** Pin the annotate-paper skill in slot 4 (the fourth prompt gives it up), as the settings card would. */
const pinSkill = (p) => sim(p, async () => {
  const h = window.__zmc.host; const s = h.getSettings();
  window.__zmc.sim.setSettingsElsewhere({ prompts: s.prompts.map((x) => (x.id === "p4" ? { ...x, slot: undefined } : x)), skills: { "annotate-paper": { slot: 4 } } });
});
const lastPrompt = (p) => sim(p, () => window.__zmc.sim.prompts.at(-1)?.text ?? "");
const INVOKE = (name) => new RegExp(`Use my "${name}" skill\\. Before you answer, read \\.agents/skills/${name}/SKILL\\.md in your working folder, then do what it says for this request: `);

const LONG = (p) => sim(p, () => window.__zmc.sim.setSettingsElsewhere({ prompts: window.__zmc.host.getSettings().prompts.map((x) => ({ ...x, title: x.title + " with a much longer title that must truncate" })) }));

await test("start with: the pinned items in slot order, only in an empty chat; a prompt sends its text, a skill its plain instruction", async (p) => {
  await pinSkill(p);
  await p.waitForSelector(".pin .pin__skill");
  assert.equal(await p.locator(".pins .eyebrow").innerText(), "START WITH");
  assert.deepEqual(await p.locator(".pin__t").allInnerTexts(), ["Detailed summary", "Short summary", "Propose testable hypotheses", "Annotate paper"]);
  assert.deepEqual(await p.locator(".pin").evaluateAll((els) => els.map((e) => e.dataset.slot)), ["1", "2", "3", "4"]);
  assert.equal(await p.locator(".pin__skill").count(), 1, "only the skill has the mark");
  await p.locator(".cin").fill("x");
  assert.equal(await p.locator(".pins").isVisible(), true, "a draft does not hide the list (it goes with the empty state)");
  await p.locator(".cin").fill("");
  await p.locator(".pin", { hasText: "Short summary" }).click();
  await done(p);
  assert.match(await lastPrompt(p), /<zotero-context>[\s\S]*<\/zotero-context>\n\nSummarize this paper in five sentences\.$/);
  assert.equal(await p.locator(".pins").count(), 0, "not in a chat with messages");
  await p.locator('button[aria-label="New chat"]').click();
  await p.locator(".pin", { hasText: "Annotate paper" }).focus();
  await p.keyboard.press("Enter");
  await done(p);
  assert.equal(await p.locator(".ubub__text").first().innerText(), "/annotate-paper", "the transcript shows what was asked");
  const text = await lastPrompt(p);
  assert.match(text, INVOKE("annotate-paper"));
  assert.match(text, /^<zotero-context>[\s\S]*Bertrand and Mullainathan 2004[\s\S]*<\/zotero-context>\n\nUse my/, "the context chips go first, as usual");
  assert.match(text, /for this request: what I have open\.$/);
  assert.deepEqual(await sim(p, () => window.__zmc.host.skills.used.map((u) => u.name)), ["annotate-paper"], "the skill was put in the agent's folder first");
  // the shortcut runs the same thing
  await p.locator('button[aria-label="New chat"]').click();
  await sim(p, () => window.__zmc.panel.runPrompt(4));
  await done(p);
  assert.match(await lastPrompt(p), INVOKE("annotate-paper"));
});

for (const width of [420, 300]) {
  await test(`start with: long titles stay on one line with an ellipsis at ${width}px; the full text is the tooltip; nothing overflows`, async (p) => {
    await LONG(p);
    await p.waitForFunction(() => /must truncate/.test(window.__zmc.shadow.querySelector(".pin__t").textContent));
    const rows = await p.locator(".pin").evaluateAll((els) => els.map((e) => { const t = e.querySelector(".pin__t"), k = e.querySelector(".pin__k").getBoundingClientRect(), r = e.getBoundingClientRect(); return { h: Math.round(r.height), cut: t.scrollWidth > t.clientWidth, kIn: k.right <= r.right + 0.5 && k.width > 0, title: e.title }; }));
    assert.equal(rows.length, 4);
    for (const r of rows) assert.deepEqual([r.h, r.cut, r.kIn], [36, true, true], JSON.stringify(r));
    assert.match(rows[0].title, /^Detailed summary with a much longer title that must truncate\n/, "the tooltip has the whole title, then the prompt");
    assert.deepEqual(await p.evaluate(OVERFLOW), []);
  }, { width });
}

await test("start with: disabled while the agent is not ready", async (p) => {
  await p.waitForSelector(".pin");
  assert.deepEqual(await p.locator(".pin").evaluateAll((els) => els.map((e) => e.disabled)), [true, true, true, true]);
}, { params: { doctor: "backend" } });

await test("start with: nothing pinned shows the hint; Edit opens Settings at Skills and prompts", async (p) => {
  await sim(p, () => window.__zmc.sim.setSettingsElsewhere({ prompts: window.__zmc.host.getSettings().prompts.map((x) => ({ ...x, slot: undefined })) }));
  await p.waitForSelector(".pins__none");
  assert.equal(await p.locator(".pin").count(), 0);
  assert.match(await p.locator(".pins__none").innerText(), /^Pin up to four skills or prompts in Settings to start with them here, or type \/ to browse them all\.$/);
  await p.locator(".pins").getByRole("button", { name: "Edit" }).click();
  await p.waitForSelector("#skills");
  const top = await p.evaluate(() => { const r = window.__zmc.shadow; return Math.round(r.querySelector("#skills").getBoundingClientRect().top - r.querySelector(".vw__body").getBoundingClientRect().top); });
  assert.ok(top >= -1 && top < 40, "scrolled to the card: " + top);
});

await test("start with: a pinned skill that is gone says so instead of sending; off items are not pinned", async (p) => {
  await pinSkill(p);
  await sim(p, () => window.__zmc.host.skills.files.delete("annotate-paper"));
  await p.locator(".pin", { hasText: "Annotate paper" }).click();
  await p.waitForSelector(".notice--warn");
  assert.match(await p.locator(".notice--warn").innerText(), /no longer in your skills folder/);
  assert.equal(await sim(p, () => window.__zmc.sim.prompts.length), 0);
});

await test("/ menu: opens on / at the start, filters as you type, arrows and Enter pick; a skill fills /name and its extra words go along", async (p) => {
  await p.locator(".cin").click();
  await p.keyboard.type("/");
  await p.waitForSelector(".pop--slash .pop__i");
  assert.deepEqual(await p.locator(".pop--slash .pop__h").allInnerTexts(), ["Skills", "Prompts"], "no Agent group before the agent offers anything");
  assert.equal(await p.locator('.pop--slash .pop__i[data-group="Skills"]').count(), 3, "two of mine and create-skill");
  await p.keyboard.type("rea");
  assert.equal(await p.locator(".pop--slash .pop__i--on .pop__t").innerText(), "/reading-note");
  await p.keyboard.press("ArrowDown");
  await p.keyboard.press("ArrowUp");
  assert.equal(await p.locator(".cin").getAttribute("aria-activedescendant"), "zmc-slash-0");
  await p.keyboard.press("Enter");
  assert.equal(await p.locator(".pop--slash").isVisible(), false);
  assert.equal(await p.locator(".cin").inputValue(), "/reading-note ");
  await p.keyboard.type("focus on the methods");
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => window.__zmc.sim.prompts.length === 1); // (the fake's scripted answer to a "note" asks a permission)
  const text = await lastPrompt(p);
  assert.match(text, INVOKE("reading-note"));
  assert.match(text, /for this request: focus on the methods$/);
  assert.equal(await p.locator(".ubub__text").first().innerText(), "/reading-note focus on the methods");
});

await test("/ menu: Esc closes and keeps the text; Tab picks a prompt (its text, to edit); not mid-sentence; off skills are not listed", async (p) => {
  await sim(p, () => window.__zmc.sim.setSettingsElsewhere({ skills: { "reading-note": { off: true } } }));
  await p.locator(".cin").click();
  await p.keyboard.type("/");
  await p.waitForSelector(".pop--slash .pop__i");
  assert.equal(await p.locator('.pop--slash .pop__i[data-id="reading-note"]').count(), 0, "an off skill is not offered");
  await p.keyboard.press("Escape");
  assert.equal(await p.locator(".pop--slash").isVisible(), false);
  assert.equal(await p.locator(".cin").inputValue(), "/");
  await p.keyboard.type("sho");
  await p.waitForSelector(".pop--slash .pop__i--on");
  await p.keyboard.press("Tab");
  assert.equal(await p.locator(".cin").inputValue(), "Summarize this paper in five sentences.");
  assert.equal(await sim(p, () => window.__zmc.sim.prompts.length), 0, "a prompt waits for Send");
  await p.locator(".cin").fill("");
  await p.keyboard.type("hello /ann");
  assert.equal(await p.locator(".pop--slash").isVisible(), false, "only at the start of the message");
  await p.locator(".cin").fill("");
  await p.keyboard.type("/zzz");
  await p.waitForFunction(() => /Nothing called/.test(window.__zmc.shadow.querySelector(".pop--slash .pop__status").textContent));
});

await test("/ menu: Summarise now joins (Agent) once the agent offers /compact, and runs it", async (p) => {
  await send(p, "hello");
  await done(p);
  await p.locator(".cin").click();
  await p.keyboard.type("/sum");
  await p.waitForSelector('.pop--slash .pop__i[data-group="Agent"]');
  assert.deepEqual(await p.locator(".pop--slash .pop__h").allInnerTexts(), ["Skills", "Prompts", "Agent"], "a skill whose description says summary, and the summary prompts, match too");
  await p.keyboard.type("marise");
  await p.waitForFunction(() => window.__zmc.shadow.querySelectorAll(".pop--slash .pop__i").length === 1);
  assert.equal(await p.locator(".pop--slash .pop__i--on .pop__t").innerText(), "Summarise now");
  await p.keyboard.press("Enter");
  assert.equal(await p.locator(".cin").inputValue(), "");
  await p.waitForSelector(".notice", { timeout: 8000 });
  assert.match(await p.locator(".notice").last().innerText(), /summarised/);
});

await test("settings card: pins (four at most, the shortcut shown), off unpins, delete asks first; Create with the agent", async (p) => {
  await p.locator('button[aria-label="Settings"]').click();
  await p.waitForSelector(".sp");
  assert.match(await p.locator('button[aria-label^="Unpin Detailed summary"]').innerText(), /1/);
  await p.locator('button[aria-label="Pin /annotate-paper"]').click();
  await p.waitForSelector(".sp__msg");
  assert.match(await p.locator(".sp__msg").innerText(), /Four are pinned/);
  await p.locator('button[aria-label^="Unpin Short summary"]').click();
  await p.locator('button[aria-label="Pin /annotate-paper"]').click();
  await p.waitForFunction(() => window.__zmc.host.getSettings().skills?.["annotate-paper"]?.slot === 2);
  await p.locator('input[aria-label="Use /annotate-paper"]').uncheck();
  await p.waitForFunction(() => { const v = window.__zmc.host.getSettings().skills?.["annotate-paper"]; return v?.off && !v.slot; });
  assert.equal(await p.locator('button[aria-label="Pin /annotate-paper"]').isDisabled(), true, "an off item can't be pinned");
  // delete: from the editor, with a confirm in the row's place
  await p.locator('button[aria-label="Edit /reading-note"]').click();
  await p.waitForSelector(".sp__src");
  assert.match(await p.locator(".sp__src").inputValue(), /^---\nname: reading-note/);
  await p.getByRole("button", { name: "Delete /reading-note" }).click();
  assert.match(await p.locator(".sp--confirm").innerText(), /Delete the skill reading-note and its folder\?/);
  await p.locator(".sp--confirm").getByRole("button", { name: "Cancel" }).click();
  assert.equal(await sim(p, () => window.__zmc.host.skills.files.has("reading-note")), true);
  await p.locator('button[aria-label="Edit /reading-note"]').click();
  await p.getByRole("button", { name: "Delete /reading-note" }).click();
  await p.locator(".sp--confirm").getByRole("button", { name: "Delete", exact: true }).click();
  await p.waitForFunction(() => !window.__zmc.host.skills.files.has("reading-note"));
  await p.waitForFunction(() => !window.__zmc.shadow.querySelector('button[aria-label="Edit /reading-note"]'));
  assert.equal(await p.locator('button[aria-label="Edit /create-skill"]').count(), 0, "the built-in one has no edit or delete");
  // edit a skill and save
  await p.locator('button[aria-label="Edit /annotate-paper"]').click();
  await p.locator(".sp__src").fill("---\nname: annotate-paper\ndescription: Changed.\n---\nBody\n");
  await p.getByRole("button", { name: "Save", exact: true }).click();
  await p.waitForFunction(() => /Changed\./.test(window.__zmc.shadow.querySelector("#skills").textContent));
  await p.getByRole("button", { name: "Reveal in Finder" }).or(p.getByRole("button", { name: "Reveal in file manager" })).click();
  assert.equal(await sim(p, () => window.__zmc.host.skills.revealed), 1);
  await p.getByRole("button", { name: "Create with the agent" }).click();
  await p.waitForSelector(".composer");
  assert.equal(await p.locator(".cin").inputValue(), "/create-skill ");
});

await test("Add skill: the full text, what is copied and what is left out, the safety line; keep scripts only when ticked; a bad name is refused", async (p) => {
  await p.locator('button[aria-label="Settings"]').click();
  await p.waitForSelector(".sp");
  await p.getByRole("button", { name: "Add skill…" }).click();
  await p.waitForSelector(".imp");
  assert.match(await p.locator(".imp__warn").innerText(), /acts with your permissions\. Only add skills you trust or wrote\./);
  assert.match(await p.locator(".imp__pre").innerText(), /# Explain the figures[\s\S]*palette\.csv for any drawing\./, "the whole SKILL.md");
  assert.deepEqual(await p.locator(".imp__list:not(.imp__list--skip) .imp__f").allInnerTexts(), ["SKILL.md", "examples.md", "palette.csv"]);
  assert.deepEqual(await p.locator(".imp__list--skip .imp__f").allInnerTexts(), [".DS_Store", "helpers/render.py", "install.sh", "refs"]);
  assert.deepEqual(await p.locator(".imp__list--skip .imp__why").allInnerTexts(), ["hidden", "a script or program", "a script or program", "a link (only real files are copied)"]);
  assert.match(await p.locator(".imp__keep").innerText(), /Also copy the 2 files .* your agent may run them/);
  await p.locator('.imp input[data-fid="imp:name"]').fill("Bad Name");
  await p.getByRole("button", { name: "Add skill", exact: true }).click();
  assert.match(await p.locator(".imp__err").innerText(), /lowercase/);
  await p.locator('.imp input[data-fid="imp:name"]').fill("figure-explainer");
  await p.getByRole("button", { name: "Add skill", exact: true }).click();
  await p.waitForSelector(".imp", { state: "detached" });
  assert.deepEqual(await sim(p, () => window.__zmc.host.skills.added), [{ name: "figure-explainer", keepSkipped: false }], "scripts left out unless ticked");
  assert.match(await p.locator(".sp__msg").innerText(), /Added figure-explainer/);
  assert.ok(await p.locator('button[aria-label="Edit /figure-explainer"]').isVisible());
  // again, keeping the scripts; a taken name is refused; Cancel adds nothing
  await p.getByRole("button", { name: "Add skill…" }).click();
  await p.getByRole("button", { name: "Add skill", exact: true }).click();
  assert.match(await p.locator(".imp__err").innerText(), /already have a skill called/);
  await p.locator('.imp input[data-fid="imp:name"]').fill("figure-explainer-2");
  await p.locator(".imp__keep input").check();
  await p.getByRole("button", { name: "Add skill", exact: true }).click();
  await p.waitForSelector(".imp", { state: "detached" });
  assert.deepEqual((await sim(p, () => window.__zmc.host.skills.added)).at(-1), { name: "figure-explainer-2", keepSkipped: true });
  await p.getByRole("button", { name: "Add skill…" }).click();
  await p.locator(".imp").getByRole("button", { name: "Cancel" }).click();
  assert.equal(await sim(p, () => window.__zmc.host.skills.added.length), 2);
  // a cancelled picker shows nothing
  await sim(p, () => { window.__zmc.host.skills.nextPick = null; });
  await p.getByRole("button", { name: "Add skill…" }).click();
  await p.waitForTimeout(100);
  assert.equal(await p.locator(".imp").count(), 0);
});


// no horizontal overflow at 300 px in any state: nothing may stick out of the panel except inside scroll containers
// (the steps find their buttons by place, not by their English labels, since they also run in other languages)
for (const [name, params, run] of [
  ["empty", {}, async () => {}],
  ["answer", {}, async (p) => { await send(p, "compare"); await done(p); await p.locator(".foot__src").click(); await p.locator(".step__row").first().click(); }],
  ["chips", { ctx: "area" }, async (p) => { await p.locator(".cin").click(); await p.keyboard.type("@Discrim"); await p.waitForSelector(".pop__i"); await p.keyboard.press("Enter"); await p.waitForTimeout(200); }],
  ["long model name", {}, async (p) => {
    await p.waitForFunction(() => /Sonnet/.test(window.__zmc.shadow.querySelector(".pick--model").textContent) && window.__zmc.shadow.querySelector(".pick--model .pick__e"));
    await p.evaluate(() => { window.__zmc.shadow.querySelector(".pick--model .pick__t").textContent = "Claude Opus 5.5 with a very long name and a million tokens of context"; });
    const t = await p.evaluate(() => { const e = window.__zmc.shadow.querySelector(".pick--model .pick__e"); return [e.scrollWidth, e.clientWidth, e.textContent]; });
    assert.deepEqual([t[0] <= t[1], t[2]], [true, "Medium"], "the effort level is never the thing that truncates");
    await p.locator(".pick--model").click();
    await p.waitForSelector(".mdd .eff__track");
    const g = await p.evaluate(() => { const r = (s) => window.__zmc.shadow.querySelector(s).getBoundingClientRect(); const m = r(".mdd"), b = r(".pick--model"), c = r(".composer"); return { off: Math.abs(m.left - Math.max(c.left, Math.min(b.left - c.left, c.width - m.width) + c.left)), inside: m.right <= c.right + 1 }; });
    assert.ok(g.off < 3 && g.inside, "the dropdown opens above its own button, inside the composer");
  }],
  ["diagram", {}, async (p) => { await send(p, "draw it"); await done(p); await p.locator(".dg").first().hover(); await p.locator(".dg").first().locator(".dg__bar .iconbtn").first().click(); }],
  ["meter", {}, async (p) => { await p.evaluate(() => { window.__zmc.sim.contextUsage = { used: 176000, size: 200000 }; }); await send(p, "hello"); await done(p); await p.waitForSelector(".cnote:not([hidden])"); }],
  ["popup", {}, async (p) => { await p.locator(".ctools > .iconbtn").first().click(); await p.waitForSelector(".pop__i"); }],
  ["permission", { speed: 5 }, async (p) => { await send(p, "add a note"); await p.waitForSelector(".perm__opts"); }],
  ["error", {}, async (p) => { await send(p, "error"); await done(p, "error"); }],
  ["history", {}, async (p) => { await p.locator(".hd > button").nth(2).click(); await p.waitForSelector(".hrow__main"); }],
  ["settings", {}, async (p) => { await p.locator(".hd > button").last().click(); await p.waitForTimeout(300); }],
  ["skills card", {}, async (p) => { await p.locator(".hd > button").last().click(); await p.waitForSelector(".sp"); await p.locator('.sp:has([title="/annotate-paper"]) .sp__acts .iconbtn').click(); await p.waitForSelector(".sp__src"); await p.locator('.sp:has([title="Short summary"]) .sp__acts .iconbtn').click(); }],
  ["add skill", {}, async (p) => { await p.locator(".hd > button").last().click(); await p.waitForSelector(".sp"); await p.locator('[data-fid="sp:add"]').click(); await p.waitForSelector(".imp"); }],
  ["slash menu", {}, async (p) => { await sim(p, () => window.__zmc.sim.setSettingsElsewhere({ skills: { "annotate-paper": { slot: 4 } }, prompts: window.__zmc.host.getSettings().prompts.map((x) => (x.id === "p4" ? { ...x, slot: undefined } : x)) })); await p.locator(".cin").click(); await p.keyboard.type("/"); await p.waitForSelector(".pop--slash .pop__i"); }],
  ["start with", {}, async (p) => { await pinSkill(p); await LONG(p); await p.waitForFunction(() => /must truncate/.test(window.__zmc.shadow.querySelector(".pin__t").textContent)); }],
  ["appearance", {}, async (p) => { await p.locator(".hd > button").last().click(); await p.locator('[data-fid="image:choose"]').click(); await p.waitForSelector(".bgsw--image"); await p.locator('input[type="color"]').fill("#8a2be2"); await p.waitForFunction(() => window.__zmc.shadow.querySelector(".hex")); }],
  ["status", { doctor: "many" }, async (p) => { await p.locator(".stat").click(); await p.waitForSelector(".check"); }],
  ["setup", { doctor: "many" }, async (p) => { await p.locator(".setup").waitFor(); }],
  ["welcome", { welcome: "1", doctor: "many" }, async (p) => { await p.waitForSelector(".wrow--bad"); await p.waitForFunction(() => !window.__zmc.shadow.querySelector(".wrow--pending")); await p.locator(".wrow--bad .btn").first().click(); await p.waitForTimeout(500); }],
]) {
  for (const width of [300, 320]) for (const dark of [false, true]) {
    await test(`no overflow at ${width}px ${dark ? "dark" : "light"}: ${name}`, async (p) => { await run(p); await p.waitForTimeout(150); assert.deepEqual(await p.evaluate(OVERFLOW), []); }, { width, dark, params });
  }
  // the longest languages (German, French: about 30% longer than English) and the CJK ones, at the narrowest width
  for (const lang of ["de-DE", "fr-FR", "pt-BR", "ja-JP", "zh-TW"]) {
    await test(`no overflow at 300px in ${lang}: ${name}`, async (p) => { await run(p); await p.waitForTimeout(150); assert.deepEqual(await p.evaluate(OVERFLOW), []); }, { width: 300, params: { ...params, lang } });
  }
}

await browser.close();
console.log(`${n} passed`);
