// codex-acp v2.1.1: FastModeConfig.ts and CodexAcpServer.createSessionConfigOptions.
// Exercise the real ACP and JSON-RPC clients with an in-memory bridge and no account or model calls.
import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { AcpClient } from "../../src/agent/acp.ts";
import { backendOf } from "../../src/agent/backends.ts";
import { AcpAgentSession } from "../../src/agent/session.ts";
import type { Proc, Spawner, StartOpts } from "../../src/types.ts";

async function open(t: TestContext, opts: Partial<StartOpts> = {}, shape: "select" | "boolean" | "legacy" | "refused" | "ignored" = "select", account?: string) {
  const start: StartOpts = { backend: "codex", auth: "subscription", cwd: "/", brief: "", ...opts };
  const requests: { method: string; params: Record<string, unknown> }[] = [];
  const sessionId = start.resumeSessionId ?? "s1";
  const models = ["capable", "standard"];
  let model = "capable", effort = "medium", fast = !!start.resumeSessionId;
  const options = () => [
    { id: "model", type: "select", category: "model", currentValue: model, options: models.map(value => ({ value, name: value })) },
    { id: "reasoning_effort", type: "select", category: "thought_level", currentValue: effort, options: ["medium", "high"].map(value => ({ value, name: value })) },
    ...(model !== "capable" || shape === "legacy" ? [] : [{
      id: "fast-mode", name: "Fast mode", category: "model_config",
      ...(shape === "boolean" ? { type: "boolean", currentValue: fast } : {
        type: "select", currentValue: fast ? "on" : "off", options: [{ value: "off", name: "Off" }, { value: "on", name: "On" }],
      }),
    }]),
  ];
  let line: (data: string) => void = () => {};
  const login = (label: string) => line(JSON.stringify({ jsonrpc: "2.0", method: "_auth/status_update", params: { authStatus: { label } } }));
  const proc: Proc = {
    pid: 1, onStdoutLine(cb) { line = cb; }, onStderr() {}, exited: new Promise(() => {}), async kill() {},
    write(data) {
      const { id, method, params } = JSON.parse(data);
      requests.push({ method, params });
      const reply = (result: unknown) => line(JSON.stringify({ jsonrpc: "2.0", id, result }));
      const fail = (code: number) => line(JSON.stringify({ jsonrpc: "2.0", id, error: { code, message: "unsupported" } }));
      if (method === "initialize") return reply({ protocolVersion: 1 });
      if (method === "session/new" || method === "session/load") {
        if (account) login(account);
        return reply({
          ...(method === "session/new" ? { sessionId } : {}),
          models: {
            currentModelId: model + "[" + effort + "]",
            availableModels: models.flatMap(m => ["medium", "high"].map(e => ({ modelId: m + "[" + e + "]", name: m }))),
          },
          configOptions: options(),
        });
      }
      if (params.sessionId !== sessionId) return fail(-32602);
      if (method === "session/set_model") {
        [model, effort] = params.modelId.slice(0, -1).split("[");
        return reply({});
      }
      if (method !== "session/set_config_option" || shape === "legacy") return fail(-32601);
      if (params.configId === "model") model = params.value;
      else if (params.configId === "fast-mode") {
        if (shape === "refused") return fail(-32602);
        if (shape !== "ignored") fast = params.value === true || params.value === "on";
      } else return fail(-32602);
      return reply({ configOptions: options() });
    },
  };
  const spawner = { spawn: async () => proc } as unknown as Spawner;
  const client = await AcpClient.spawn({ spawner, command: "mock", args: [], cwd: "/", env: {} });
  const session = await AcpAgentSession.open(client, backendOf(start.backend), start);
  t.after(() => session.close());
  return {
    session, requests, login,
    fastValues: () => requests.filter(r => r.params.configId === "fast-mode").map(r => r.params.value),
    update(value: boolean) {
      fast = value;
      const update = { sessionUpdate: "config_option_update", configOptions: options() };
      line(JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update } }));
    },
  };
}

test("Codex subscription: Fast uses the live session option, independent of model and effort", async t => {
  const { session, fastValues, update } = await open(t);
  assert.equal(session.currentFast(), false);
  await session.setFast(true);
  assert.equal(session.currentFast(), true);
  await session.setEffort("high");
  await session.setFast(false);
  assert.deepEqual(fastValues(), ["on", "off"]);
  assert.equal(session.currentFast(), false);
  update(true);
  assert.equal(session.currentFast(), true);
  assert.equal(session.currentModel(), "capable");
  assert.equal(session.currentEffort(), "high");
});

test("a saved choice is applied on new and resumed sessions, including explicit off", async t => {
  const fresh = await open(t, { fast: true });
  assert.deepEqual(fresh.fastValues(), ["on"]);
  const resumed = await open(t, { resumeSessionId: "old", fast: false });
  assert.equal(resumed.requests[1]!.method, "session/load");
  assert.equal(resumed.session.currentFast(), false);
  assert.deepEqual(resumed.fastValues(), ["off"]);
  const inherited = await open(t, { resumeSessionId: "old" });
  assert.equal(inherited.session.currentFast(), true);
  assert.deepEqual(inherited.fastValues(), []);
});

test("a bridge reporting API-key login overrides the subscription setting on new and resumed chats", async t => {
  for (const opts of [{ fast: true }, { resumeSessionId: "old", fast: false }]) {
    const { session, fastValues } = await open(t, opts, "select", "Logged in using an API key");
    assert.equal(session.currentFast(), undefined);
    await assert.rejects(session.setFast(true), /unavailable/);
    await session.setModel("standard[high]");
    assert.equal(session.currentEffort(), "high");
    await session.setModel("capable");
    assert.deepEqual(fastValues(), []);
  }
});

test("an API-key status change also blocks Fast when returning to a supported model", async t => {
  const { session, fastValues, login, update } = await open(t, { fast: true }, "boolean", "ChatGPT");
  assert.equal(session.currentFast(), true);
  login("API key");
  assert.equal(session.currentFast(), undefined);
  await assert.rejects(session.setFast(false), /unavailable/);
  await session.setModel("standard");
  update(false);
  await session.setModel("capable");
  assert.deepEqual(fastValues(), [true], "only the initial ChatGPT request");
});

test("changing models refreshes Fast availability without dropping the preference or model suffixes", async t => {
  const { session, fastValues, update } = await open(t, { model: "standard", fast: true });
  assert.equal(session.currentFast(), undefined);
  assert.deepEqual(fastValues(), []);
  await assert.rejects(session.setFast(true), /unavailable/);
  await session.setModel("capable[high]");
  assert.equal(session.currentFast(), true);
  assert.deepEqual(fastValues(), ["on"]);
  assert.equal(session.currentEffort(), "high");
  await session.setModel("standard");
  assert.equal(session.currentFast(), undefined);
  await session.setModel("capable");
  assert.equal(session.currentFast(), true);
  assert.equal(session.currentEffort(), "high");
  assert.deepEqual(session.efforts().map(e => e.id), ["medium", "high"]);
  assert.deepEqual(session.models().map(m => m.id), ["capable", "standard"]);
  await session.setFast(false);
  await session.setModel("standard");
  update(true); // The bridge changed its default while no Fast option was exposed.
  await session.setModel("capable");
  assert.equal(session.currentFast(), false);
  assert.deepEqual(fastValues(), ["on", "off", "off"]);
});

test("a boolean option is sent as boolean, a refused choice never reports Fast active", async t => {
  const bool = await open(t, { fast: true }, "boolean");
  assert.deepEqual(bool.fastValues(), [true]);
  const refused = await open(t, { fast: true }, "refused");
  assert.equal(refused.session.currentFast(), false);
  await assert.rejects(refused.session.setFast(true), /unsupported/);
  assert.equal(refused.session.currentFast(), false);
  const ignored = await open(t, {}, "ignored");
  await assert.rejects(ignored.session.setFast(true), /did not confirm/);
  assert.equal(ignored.session.currentFast(), false);
});

test("no Fast requests outside subscription Codex or on a legacy bridge", async t => {
  for (const opts of [{ auth: "api-key" }, { auth: undefined }, { backend: "claude-code" }] as const) {
    const { session, fastValues } = await open(t, { ...opts, fast: true });
    assert.equal(session.currentFast(), undefined);
    await assert.rejects(session.setFast(true), /unavailable/);
    assert.deepEqual(fastValues(), []);
  }
  const legacy = await open(t, { fast: true }, "legacy");
  await legacy.session.setModel("standard[high]");
  assert.equal(legacy.session.currentFast(), undefined);
  assert.deepEqual(legacy.fastValues(), []);
  assert.equal(legacy.requests.at(-1)?.params.modelId, "standard[high]");
});
