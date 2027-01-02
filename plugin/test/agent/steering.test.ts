// Exercise the ACP client and active prompt together, with no model or login.
import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import type { ChatEvent, Proc, Spawner } from "../../src/types.ts";
import { AcpClient } from "../../src/agent/acp.ts";
import { AcpAgentSession } from "../../src/agent/session.ts";
import { backendOf } from "../../src/agent/backends.ts";

async function setup(t: TestContext, advertised = true, locked = false, backend: "codex" | "claude-code" | "antigravity" = "codex", version?: string) {
  const requests: { id: number; method: string; params: unknown }[] = [];
  let line: (s: string) => void = () => {};
  const send = (data: object) => line(JSON.stringify({ jsonrpc: "2.0", ...data }));
  const reply = (method: string, result: unknown) => send({ id: requests.filter(r => r.method === method).at(-1)!.id, result });
  const proc: Proc = {
    pid: 1, onStdoutLine(cb) { line = cb; }, onStderr() {}, exited: new Promise(() => {}), async kill() {},
    write(data) {
      const req = JSON.parse(data);
      requests.push(req);
      if (req.method === "initialize") reply(req.method, { protocolVersion: 1, agentInfo: { version }, _meta: { steering: { supported: advertised } } });
      if (req.method === "session/new") reply(req.method, { sessionId: "original" });
    },
  };
  const spawner = { spawn: async () => proc } as unknown as Spawner;
  const client = await AcpClient.spawn({ spawner, command: "mock", args: [], cwd: "/", env: {} });
  const session = await AcpAgentSession.open(client, backendOf(backend), {
    backend, auth: "subscription", cwd: "/", brief: "brief", locked,
  });
  t.after(() => session.close());
  const events: ChatEvent[] = [];
  session.on(e => events.push(e));
  const update = (update: object, sessionId = "original") => send({ method: "session/update", params: { sessionId, update } });
  const status = (type: string, id?: string) => update({ sessionUpdate: "session_info_update", _meta: { codex: { threadStatus: { type } } } }, id);
  const output = (text: string) => update({ sessionUpdate: "agent_message_chunk", content: { type: "text", text } });
  const finish = () => reply("session/prompt", { stopReason: "end_turn" });
  const reject = () => send({ id: requests.find(r => r.method === "session/prompt")!.id, error: { code: -32603, message: "old prompt failed" } });
  const ack = (outcome: string) => reply("_session/steering", { outcome });
  const answer = (index: number, frame: object) => send({ id: requests.filter(r => r.method === "session/prompt")[index]!.id, ...frame });
  return { session, status, output, finish, reject, ack, requests, events, answer };
}

test("a steer sends only its text in the same session, once, and keeps the original prompt live", async t => {
  const { session, status, output, finish, ack, requests, events } = await setup(t);
  assert.equal(await session.steer("idle"), false);
  const prompt = session.prompt({ text: "original" });
  status("active");
  output("one");
  const steer = session.steer("请只解释图 1");
  assert.equal(await session.steer("duplicate"), false);
  assert.deepEqual(requests.at(-1)!.params, { sessionId: "original", prompt: [{ type: "text", text: "请只解释图 1" }] });
  output("two");
  ack("injected");
  assert.equal(await steer, true);
  assert.equal(session.canSteer, true);
  const fail = session.steer("unsent");
  ack("failed");
  assert.equal(await fail, false);
  finish();
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "text", "steer", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
  assert.equal(requests.some(r => r.method === "session/cancel"), false);
  assert.equal(await session.steer("too late"), false);
});

test("agy keeps streaming while several prompts finish out of order on one session", { timeout: 3000 }, async t => {
  const { session, output, requests, events, answer } = await setup(t, false, false, "antigravity", "1.6.4");
  const prompt = session.prompt({ text: "question" });
  output("first");
  for (const text of ["focus on figure 1", "use Chinese"]) {
    assert.equal(await session.steer(text), true);
    assert.equal(requests.at(-1)!.method, "session/prompt");
    assert.deepEqual(requests.at(-1)!.params, { sessionId: "original", prompt: [{ type: "text", text }] });
    output("reply to " + text);
    assert.equal(events.at(-1)?.t, "text");
  }
  answer(2, { result: { stopReason: "end_turn" } });
  answer(0, { result: { stopReason: "end_turn" } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(session.canSteer, true);
  assert.equal(await session.steer("summarize"), true);
  answer(1, { result: { stopReason: "end_turn" } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(events.some(e => e.t === "turn_end"), false);
  output("summary");
  answer(3, { result: { stopReason: "end_turn" } });
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "text", "steer", "text", "steer", "text", "steer", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 4);
  assert.equal(requests.filter(r => r.method === "session/new").length, 1);
  assert.equal(requests.some(r => r.method === "session/cancel" || r.method === "_session/steering"), false);
  assert.equal(session.canSteer, false);
});

test("agy requires a known supported server version and an unlocked session", async t => {
  for (const version of [undefined, "unknown", "1.4.99", "1.5.0-beta", "1.6.4"]) {
    const { session, output, finish, requests } = await setup(t, true, version === "1.6.4", "antigravity", version);
    const prompt = session.prompt({ text: "question" });
    assert.equal(await session.steer("no"), false);
    output("answer");
    finish();
    await prompt;
    assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
  }
});

test("agy retains a rejected instruction, reports it once and continues the original answer", { timeout: 3000 }, async t => {
  const { session, output, events, requests, answer } = await setup(t, false, false, "antigravity", "1.5.0");
  const prompt = session.prompt({ text: "question" });
  assert.equal(await session.steer("keep this"), true);
  answer(1, { error: { code: -32603, message: "rejected" } });
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(events.some(e => e.t === "notice" && e.level === "warn" && e.hint === "keep this"));
  output("answer");
  answer(0, { result: { stopReason: "end_turn" } });
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "steer", "notice", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 2);
});

test("agy reports a refusal after the initial prompt finishes and preserves usage", { timeout: 3000 }, async t => {
  const { session, output, events, answer } = await setup(t, false, false, "antigravity", "1.6.4");
  const prompt = session.prompt({ text: "question" });
  output("initial");
  assert.equal(await session.steer("extra"), true);
  answer(0, { result: { stopReason: "end_turn", usage: { outputTokens: 5 } } });
  answer(1, { result: { stopReason: "refusal" } });
  await prompt;
  assert.ok(events.some(e => e.t === "turn_end" && e.stop === "refusal" && e.usage?.outputTokens === 5));
});

test("agy keeps a pending follow-up alive even if the initial prompt fails", { timeout: 3000 }, async t => {
  const { session, output, events, reject, finish } = await setup(t, false, false, "antigravity", "1.6.4");
  const prompt = session.prompt({ text: "question" });
  assert.equal(await session.steer("extra"), true);
  reject();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(events.some(e => e.t === "turn_end"), false);
  output("last words");
  finish();
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "steer", "text", "notice", "turn_end"]);
});

test("closing agy settles all pending requests even after the initial prompt finished", { timeout: 3000 }, async t => {
  const { session, answer, events } = await setup(t, false, false, "antigravity", "1.6.4");
  const prompt = session.prompt({ text: "question" });
  assert.equal(await session.steer("one"), true);
  assert.equal(await session.steer("two"), true);
  answer(0, { result: { stopReason: "end_turn" } });
  const closed = assert.rejects(prompt, /session closed/);
  await session.close();
  await closed;
  assert.equal(events.filter(e => e.t === "turn_end").length, 1);
  assert.equal(session.canSteer, false);
});

test("agy cancels all prompts with one notification, then starts the next turn cleanly", { timeout: 3000 }, async t => {
  const { session, output, events, requests, answer, finish } = await setup(t, false, false, "antigravity", "1.6.4");
  const prompt = session.prompt({ text: "question" });
  assert.equal(await session.steer("extra"), true);
  await session.cancel();
  assert.equal(await session.steer("too late"), false);
  answer(1, { error: { code: -32800, message: "cancelled" } });
  answer(0, { result: { stopReason: "end_turn" } });
  await prompt;
  assert.ok(events.some(e => e.t === "turn_end" && e.stop === "cancelled"));
  assert.equal(events.some(e => e.t === "notice"), false);
  assert.equal(requests.filter(r => r.method === "session/cancel").length, 1);
  const next = session.prompt({ text: "next" });
  output("next");
  finish();
  await next;
  assert.ok(events.some(e => e.t === "turn_end" && e.stop === "end_turn"));
});

test("Claude injects two follow-ups into one prompt and waits for its reply without Codex status updates", { timeout: 3000 }, async t => {
  const { session, output, finish, ack, requests, events } = await setup(t, true, false, "claude-code");
  const prompt = session.prompt({ text: "original" });
  output("initial");
  for (const text of ["focus on the matrix", "use a short example"]) {
    const accepted = session.steer(text);
    assert.equal(requests.at(-1)!.method, "_session/steering");
    assert.deepEqual(requests.at(-1)!.params, {
      sessionId: "original", prompt: [{ type: "text", text }], _meta: { steering: { idleBehavior: "promptRequired" } },
    });
    output("reply to " + text);
    ack("injected");
    assert.equal(await accepted, true);
  }
  finish();
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "text", "steer", "text", "steer", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/new").length, 1);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
  assert.equal(requests.some(r => r.method === "session/cancel"), false);
  assert.equal(session.canSteer, false);
});

test("Claude leaves a late steer unsent when the bridge requests a new prompt", { timeout: 3000 }, async t => {
  const { session, output, finish, ack, requests, events } = await setup(t, true, false, "claude-code");
  const prompt = session.prompt({ text: "original" });
  const accepted = session.steer("keep my draft");
  output("last words");
  finish();
  ack("promptRequired");
  assert.equal(await accepted, false);
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
});

test("Claude never waits for Codex thread status on an unexpected detached response", { timeout: 3000 }, async t => {
  const { session, output, finish, ack, requests } = await setup(t, true, false, "claude-code");
  const prompt = session.prompt({ text: "original" });
  output("initial");
  const accepted = session.steer("no automatic retry");
  ack("startedNewTurn");
  await assert.rejects(accepted, /Unknown steering result/);
  finish();
  await prompt;
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
});

for (const early of [false, true]) test("a late steer can continue in the same session, early completion = " + early, { timeout: 3000 }, async t => {
  const { session, status, output, finish, ack, requests, events } = await setup(t);
  const prompt = session.prompt({ text: "first" });
  status("active");
  output("before");
  const accepted = session.steer("more");
  finish();
  status("idle");
  if (!early) { ack("startedNewTurn"); await accepted; }
  status("active");
  status("idle", "another-session");
  output("after");
  assert.equal(events.some(e => e.t === "turn_end"), false);
  status("idle");
  if (early) ack("startedNewTurn");
  assert.equal(await accepted, true);
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "text", "steer", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
  assert.equal(requests.filter(r => r.method === "session/new").length, 1);
});

for (const mode of ["late first active", "repeated active", "old request failed"]) {
  test("a detached answer stays live after " + mode, { timeout: 3000 }, async t => {
    const { session, status, output, finish, reject, ack, requests, events } = await setup(t);
    const original = session.prompt({ text: "question" });
    if (mode !== "late first active") status("active");
    const accepted = session.steer("more");
    if (mode !== "old request failed") status("active");
    if (mode === "old request failed") reject(); else finish();
    status("idle");
    ack("startedNewTurn");
    assert.equal(await accepted, true);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(events.some(e => e.t === "turn_end"), false);
    status("active");
    output("continued");
    status("idle");
    await original;
    assert.ok(events.some(e => e.t === "text" && e.delta === "continued"));
    assert.equal(events.filter(e => e.t === "turn_end").length, 1);
    assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
    // A rejected prompt must not leave an unresolved continuation on the session.
    const next = session.prompt({ text: "another question" });
    output("next");
    finish();
    await next;
  });
}

test("two late steers can be acknowledged before the preceding turn's idle", { timeout: 3000 }, async t => {
  const { session, status, output, finish, ack, requests, events } = await setup(t);
  const prompt = session.prompt({ text: "first" });
  status("active");
  const first = session.steer("second");
  finish();
  status("idle");
  ack("startedNewTurn");
  assert.equal(await first, true);
  status("active");
  output("second");
  await new Promise(resolve => setImmediate(resolve)); // prompt is awaiting this continuation
  const second = session.steer("third");
  ack("startedNewTurn");
  assert.equal(await second, true);
  status("idle");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(events.some(e => e.t === "turn_end"), false);
  status("active");
  output("third");
  status("idle");
  await prompt;
  assert.deepEqual(events.map(e => e.t), ["turn_start", "steer", "text", "steer", "text", "turn_end"]);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
  assert.equal(requests.filter(r => r.method === "session/new").length, 1);
});

test("Stop releases a detached turn even if its final status never arrives", { timeout: 3500 }, async t => {
  const { session, status, finish, ack, events, requests } = await setup(t);
  const original = session.prompt({ text: "question" });
  status("active");
  const accepted = session.steer("continue");
  finish();
  status("idle");
  ack("startedNewTurn");
  assert.equal(await accepted, true);
  status("active");
  await session.cancel();
  await original;
  assert.ok(events.some(e => e.t === "turn_end" && e.stop === "cancelled"));
  assert.equal(requests.filter(r => r.method === "session/cancel").length, 1);
  assert.equal(requests.filter(r => r.method === "session/prompt").length, 1);
});

for (const backend of ["codex", "claude-code"] as const) test(backend + ": capability, locked prompts and stop prevent injection", async t => {
  for (const [advertised, locked] of [[false, false], [true, true], [true, false]]) {
    const { session, finish, requests } = await setup(t, advertised, locked, backend);
    const prompt = session.prompt({ text: "question" });
    if (!locked && advertised) await session.cancel();
    assert.equal(await session.steer("no"), false);
    finish();
    await prompt;
    assert.equal(requests.some(r => r.method === "_session/steering"), false);
  }
});
