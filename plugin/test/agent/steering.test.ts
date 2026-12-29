// Exercise the ACP client and active prompt together, with no model or login.
import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import type { ChatEvent, Proc, Spawner } from "../../src/types.ts";
import { AcpClient } from "../../src/agent/acp.ts";
import { AcpAgentSession } from "../../src/agent/session.ts";
import { backendOf } from "../../src/agent/backends.ts";

async function setup(t: TestContext, advertised = true, locked = false) {
  const requests: { id: number; method: string; params: unknown }[] = [];
  let line: (s: string) => void = () => {};
  const send = (data: object) => line(JSON.stringify({ jsonrpc: "2.0", ...data }));
  const reply = (method: string, result: unknown) => send({ id: requests.filter(r => r.method === method).at(-1)!.id, result });
  const proc: Proc = {
    pid: 1, onStdoutLine(cb) { line = cb; }, onStderr() {}, exited: new Promise(() => {}), async kill() {},
    write(data) {
      const req = JSON.parse(data);
      requests.push(req);
      if (req.method === "initialize") reply(req.method, { protocolVersion: 1, _meta: { steering: { supported: advertised } } });
      if (req.method === "session/new") reply(req.method, { sessionId: "original" });
    },
  };
  const spawner = { spawn: async () => proc } as unknown as Spawner;
  const client = await AcpClient.spawn({ spawner, command: "mock", args: [], cwd: "/", env: {} });
  const session = await AcpAgentSession.open(client, backendOf("codex"), {
    backend: "codex", auth: "subscription", cwd: "/", brief: "brief", locked,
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
  return { session, status, output, finish, reject, ack, requests, events };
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

test("capability, locked prompts and stop prevent injection", async t => {
  for (const [advertised, locked] of [[false, false], [true, true], [true, false]]) {
    const { session, finish, requests } = await setup(t, advertised, locked);
    const prompt = session.prompt({ text: "question" });
    if (!locked && advertised) await session.cancel();
    assert.equal(await session.steer("no"), false);
    finish();
    await prompt;
    assert.equal(requests.some(r => r.method === "_session/steering"), false);
  }
});
