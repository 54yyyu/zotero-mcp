// Run after scripts/preview.mjs. Only the preview's FakeSession is extended.
import assert from "node:assert/strict";
import { openPanel, PW } from "./lib.mjs";

const { chromium } = await import(PW);
const browser = await chromium.launch({ executablePath: process.env.ZMC_CHROMIUM });
try {
  const p = await openPanel(browser, { width: 300, height: 720, params: { ctx: "none", nohistory: 1, lang: "zh-CN" } });
  p.setDefaultTimeout(6000);
  await p.evaluate(() => {
    const { host, sim } = window.__zmc;
    const start = host.runtime.start.bind(host.runtime);
    sim.steers = [];
    sim.stops = 0;
    host.runtime.start = async (...args) => {
      const session = await start(...args);
      const emit = session.emit.bind(session);
      const stream = session.stream.bind(session);
      const cancel = session.cancel.bind(session);
      let turn;
      session.emit = event => {
        if (event.t === "turn_start") {
          turn = event.turn;
          emit({ t: "notice", level: "info", message: "用量", context: { used: 3000, size: 10000 } });
        }
        emit(event);
      };
      // Leave the original prompt, transcript and cancellation logic intact. Gate just
      // the end of the scripted answer, separately from each steering acknowledgement.
      session.stream = async (...parts) => {
        await stream(...parts);
        await new Promise(resolve => {
          sim.finish = () => {
            sim.finish = null;
            if (!session.cancelled) session.emit({ t: "text", turn, delta: "后续回答。" });
            resolve();
          };
        });
      };
      session.cancel = async () => {
        sim.stops++;
        await cancel();
        sim.finish?.();
      };
      Object.defineProperty(session, "canSteer", { get: () => sim.supported });
      session.steer = async function (text) {
        const id = turn;
        sim.steers.push({ turn: id, text });
        const outcome = await new Promise(resolve => { sim.ack = resolve; });
        if (outcome === "unknown") throw new Error("No acknowledgement");
        if (outcome === "failed") return false;
        this.emit({ t: "steer", turn: id, text });
        return true;
      };
      return session;
    };
  });

  const input = p.locator(".cin");
  const add = p.locator(".hd > button").nth(1);
  const history = p.locator(".hd > button").nth(2);
  const steer = p.locator(".send--steer");
  const stop = p.locator(".send--stop");
  const notes = p.locator(".steer-note__text");
  const startTurn = async (question, supported = true) => {
    await p.evaluate(enabled => {
      window.__zmc.sim.supported = enabled;
      window.__zmc.sim.nextAnswer = "回答开头。";
    }, supported);
    await input.fill(question);
    await input.press("Enter");
    await p.waitForFunction(() => !!window.__zmc.sim.finish);
    await p.locator('.msg--assistant[data-state="running"]').waitFor();
    await stop.waitFor();
  };
  const pending = async () => {
    await p.waitForFunction(() => !!window.__zmc.sim.ack);
    await p.locator(".send--steer:disabled").waitFor();
    assert.ok(await stop.isEnabled());
  };
  const ack = (result = "accepted") => p.evaluate(outcome => {
    const { sim } = window.__zmc;
    const resolve = sim.ack;
    sim.ack = null;
    resolve(outcome);
  }, result);
  const stats = () => p.evaluate(() => {
    const { sim } = window.__zmc;
    return [sim.prompts.length, sim.steers.length, sim.stops];
  });

  await startTurn("概括研究结果");
  assert.ok(await steer.isHidden());
  const first = "先解释图一";
  await input.fill(first);
  await steer.waitFor();
  assert.equal(await steer.getAttribute("aria-label"), "引导");
  assert.ok(await p.locator(".ctools").evaluate(bar => {
    const bounds = bar.closest(".composer").getBoundingClientRect();
    const steer = bar.querySelector(".send--steer").getBoundingClientRect();
    const stop = bar.querySelector(".send--stop").getBoundingClientRect();
    return Math.abs((steer.top + steer.bottom) - (stop.top + stop.bottom)) < 2 && steer.right <= stop.left &&
      [...bar.children].every(el => {
        const r = el.getBoundingClientRect();
        return !r.width || (r.left >= bounds.left - 1 && r.right <= bounds.right + 1);
      });
  }), "steer and stop fit side by side at 300px");
  await input.evaluate(el => {
    for (const ime of [{ isComposing: true }, { keyCode: 229 }]) {
      el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true, ...ime }));
    }
  });
  assert.deepEqual(await stats(), [1, 0, 0], "IME confirmation did not steer or stop");
  await input.press("Enter");
  await input.press("Enter");
  await pending();
  assert.deepEqual(await stats(), [1, 1, 0]);
  assert.equal(await input.inputValue(), first);
  await ack();
  await notes.first().waitFor();
  assert.equal(await input.inputValue(), "");
  assert.ok(await stop.isVisible());

  const second = "给出样本量";
  await input.fill(second);
  await steer.click();
  await pending();
  await input.fill("刚刚写的新草稿");
  await ack();
  await notes.nth(1).waitFor();
  assert.equal(await input.inputValue(), "刚刚写的新草稿", "a late acknowledgement preserves newer edits");

  await p.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ enterToSend: false }));
  await input.fill("补充局限");
  await input.press("End");
  await input.press("Enter");
  assert.equal(await input.inputValue(), "补充局限\n");
  assert.deepEqual(await stats(), [1, 2, 0]);
  for (const [status, message] of [["failed", "引导未送达"], ["unknown", "无法确认引导是否送达"]]) {
    await input.press("Control+Enter");
    await pending();
    await ack(status);
    await p.locator(".notice__msg").filter({ hasText: message }).waitFor();
    assert.equal(await input.inputValue(), "补充局限\n");
    assert.equal(await notes.count(), 2);
    assert.ok(await steer.isEnabled());
  }
  await p.evaluate(() => window.__zmc.sim.setSettingsElsewhere({ enterToSend: true }));
  const third = "结尾加上" + "对照组".repeat(24);
  await input.fill(third);
  await input.press("Enter");
  await pending();
  await add.click();
  await input.fill("另一个标签的草稿");
  await ack();
  assert.equal(await input.inputValue(), "另一个标签的草稿");
  assert.equal(await notes.count(), 0);
  await p.locator(".tabs__label").first().click();
  await notes.nth(2).waitFor();
  assert.equal(await input.inputValue(), "");
  assert.ok(await notes.nth(2).evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  assert.deepEqual(await stats(), [1, 5, 0], "all steering attempts used a single uninterrupted prompt");
  await p.evaluate(() => window.__zmc.sim.finish());
  await p.locator('.msg--assistant[data-state="end_turn"]').waitFor();
  await stop.waitFor({ state: "hidden" });
  const accepted = [first, second, third];
  assert.deepEqual(await notes.allTextContents(), accepted);
  assert.equal(await p.locator(".msg--user").count(), 1);
  assert.ok((await p.locator(".msg--assistant").textContent()).includes("后续回答。"));

  // Close the original tab so reopening has to replay the persisted events.
  await p.locator(".tabs__close").first().click();
  assert.equal(await input.inputValue(), "另一个标签的草稿");
  await history.click();
  await p.locator(".hrow__main").click();
  await notes.nth(2).waitFor();
  assert.deepEqual(await notes.allTextContents(), accepted);
  const log = await p.evaluate(async () => {
    const { host } = window.__zmc;
    const [s] = await host.sessions();
    const events = await host.loadEvents(s.id);
    const turn = events.find(e => e.t === "turn_start").turn;
    return events.filter(e => e.t === "steer").map(e => [e.turn === turn, e.text]);
  });
  assert.deepEqual(log, accepted.map(text => [true, text]));

  await add.click();
  await startTurn("不支持引导的智能体", false);
  await input.fill("把这段留给下一轮");
  assert.ok(await steer.isHidden());
  await input.press("Enter");
  assert.deepEqual(await stats(), [2, 5, 0]);
  assert.equal(await input.inputValue(), "把这段留给下一轮");
  await input.press("Escape");
  await p.locator('.msg--assistant[data-state="cancelled"]').waitFor();
  await add.click();
  await startTurn("再试一次");
  await input.fill("尚未送出的引导");
  await steer.waitFor();
  await stop.click();
  await p.locator('.msg--assistant[data-state="cancelled"]').waitFor();
  assert.equal(await input.inputValue(), "尚未送出的引导");
  assert.deepEqual(await stats(), [3, 5, 2]);
  assert.deepEqual(p.errors, []);
  console.log("PASS steering, IME, send keys, duplicate prevention, drafts, tabs, failure, replay, narrow layout and stop");
} finally {
  await browser.close();
}
