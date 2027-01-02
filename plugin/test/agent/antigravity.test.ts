import assert from "node:assert/strict";
import { test } from "node:test";
import { BACKENDS, isNative, resumeCommand } from "../../src/agent/backends.ts";
import { createRuntime } from "../../src/agent/runtime.ts";
import { withDefaults } from "../../src/zotero/defaults.ts";
import type { Proc, Spawner } from "../../src/types.ts";

test("Antigravity uses native ACP and subscription sign-in", () => {
  assert.equal(withDefaults({}).auth.antigravity, "subscription");
  assert.ok(isNative(BACKENDS.antigravity));
  assert.match(resumeCommand("antigravity", "/work", "abc")!, /agy --conversation abc/);
});

test("native agy uses the Windows install location and reopens an existing session", async () => {
  const bin = "C:\\Local\\agy\\bin";
  let listener = (_line: string) => {};
  const proc: Proc = {
    pid: 1, onStdoutLine(cb) { listener = cb; }, onStderr() {}, exited: new Promise(() => {}), async kill() {},
    write(line) {
      const { id, method, params } = JSON.parse(line);
      const reply = (result: unknown) => listener(JSON.stringify({ jsonrpc: "2.0", id, result }));
      if (method === "initialize") return reply({ protocolVersion: 1, agentCapabilities: { loadSession: true } });
      assert.equal(method, "session/load");
      assert.equal(params.sessionId, "session1");
      reply({ configOptions: [{ id: "model", category: "model", type: "select", currentValue: "model1", options: [{ value: "model1", name: "Model 1" }] }] });
    },
  };
  const spawner: Spawner = {
    windows: true, async baseEnv() { return { LOCALAPPDATA: "C:\\Local", PATH: "", google_api_key: "test", LANG: "en_US" }; },
    async run() { throw new Error("no npm or login subprocess"); },
    async pathSearch(name, env) { return name === "agy" && env.PATH!.includes(bin) ? bin + "\\agy.exe" : null; },
    async spawn(command, args, { env }) {
      assert.equal(command, bin + "\\agy.exe");
      assert.deepEqual(args, ["acp"]);
      assert.equal(env.LANG, "en_US");
      assert.equal(env.google_api_key, undefined);
      assert.equal(env.GEMINI_API_KEY, undefined);
      return proc;
    },
  };
  const runtime = createRuntime({ spawner, bridgeDir: "/unused" });
  const opts = { backend: "antigravity" as const, cwd: "C:\\work", brief: "", resumeSessionId: "session1", env: { GEMINI_API_KEY: "test" } };
  const session = await runtime.start(opts);
  assert.equal(session.currentModel(), "model1");
  await session.close();
  await assert.rejects(runtime.start({ ...opts, locked: true }), /Antigravity/);
});
