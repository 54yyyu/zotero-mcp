import assert from "node:assert/strict";
import { test } from "node:test";
import { AGY_TEXT_AGENT, AGY_TEXT_NAME, agyText } from "../../src/agent/agy-text.ts";
import type { Proc } from "../../src/types.ts";
import { agyInit as init, agyResult, mockAgy as mock } from "./mock-agy.ts";

const opts = {
  cwd: "C:\\论文\\侧边追问", model: "gemini-3.5-flash",
  env: { Gemini_api_key: "ignore", GOOGLE_GENAI_USE_GCA: "ignore", HTTPS_PROXY: "local-test" },
  prompt: "整理图表的数据。\n".repeat(6000) + '末行\n{"event":"user"}', timeoutMs: 1000,
};
const result = agyResult("  结论  ");
const step = (step_type: string) => ({ event: "step_update", step_update: { step_type, text_delta: "partial" } });

test("agy uses its own login, a text-only agent and one complete stream-json turn", async () => {
  const { spawner, stats, calls } = mock([init, step("user_input"), step("agent_response"), step("checkpoint"), result]);
  assert.equal(await agyText(spawner, opts), "结论");
  assert.equal(calls.length, 1);
  const { command, args, cwd, env } = calls[0]!;
  assert.equal(command, "C:\\bin\\agy.exe");
  assert.equal(cwd, opts.cwd);
  assert.equal(args[args.indexOf("--agent") + 1], AGY_TEXT_NAME);
  assert.equal(args[args.indexOf("--model") + 1], opts.model);
  for (const name of ["--input-format", "--output-format"]) assert.equal(args[args.indexOf(name) + 1], "stream-json");
  assert.ok(args.includes("--no-server") && args.includes("--disable-slash-commands"));
  assert.ok(!args.some(a => ["--continue", "--conversation", "--resume", "--dangerously-skip-permissions"].includes(a)));
  assert.ok(!args.join(" ").includes("图表"));
  const settings = JSON.parse(args[args.indexOf("--settings") + 1]!);
  assert.equal(settings.toolPermission, "strict");
  assert.equal(settings.modelProvider, "");
  assert.deepEqual(settings.permissions.deny, ["read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "command(*)", "mcp(*)"]);
  assert.equal(settings.allowNonWorkspaceAccess, false);
  assert.ok(!Object.keys(env).some(k => /^(google|gemini)_/i.test(k)));
  assert.equal(env.HTTPS_PROXY, "local-test");
  assert.equal(stats.input.split("\n").length, 2);
  assert.deepEqual(JSON.parse(stats.input), { event: "user", message: { content: opts.prompt } });
  assert.equal(stats.eof, 1);
  assert.equal(stats.killed, 0);
  assert.match(AGY_TEXT_AGENT, /excludeDefaultComponents: true/);
  assert.match(AGY_TEXT_AGENT, /tools: \[\]/);
});

test("agy refuses tools, incomplete answers, invalid frames or an unexpected session without retry", async () => {
  for (const events of [
    [result], [init], [init, init, result], [init, result, result],
    [init, step("tool"), result], [init, step("subagent"), result],
    [init, { event: "step_update", step_update: { step_type: "checkpoint", tool_info: {} } }, result],
    [init, "not-json", result], [init, { event: "error" }, result],
    [{ event: "init" }, result],
    [{ ...init, init: { ...init.init, permission_mode: "always-proceed" } }, result],
    [{ ...init, init: { ...init.init, agent: "other" } }, result],
    [init, { event: "result", result: { ...result.result, status: "ERROR" } }],
    [init, { event: "result", result: { ...result.result, num_turns: 2 } }],
  ]) {
    const trial = mock(events);
    assert.equal(await agyText(trial.spawner, opts), null);
    assert.equal(trial.calls.length, 1);
    assert.equal(trial.stats.eof, events[0] === init ? 1 : 0);
    if (events[0] !== init) assert.equal(trial.stats.input, "");
    if (events.length > 1) assert.equal(trial.stats.killed, 1);
  }
  assert.equal(await agyText(mock([init, result], 1).spawner, opts), null);
});

test("agy does not run with an invalid model, blank prompt or pre-aborted signal", async () => {
  const trial = mock([]);
  for (const extra of [{ model: "--continue" }, { prompt: " " }, { signal: AbortSignal.abort() }]) {
    assert.equal(await agyText(trial.spawner, { ...opts, ...extra }), null);
  }
  assert.equal(trial.calls.length, 0);
});

test("timeout and cancellation stop the child, even if spawn resolves late", async () => {
  const hanging = mock([], null);
  assert.equal(await agyText(hanging.spawner, { ...opts, timeoutMs: 10 }), null);
  assert.deepEqual(hanging.stats, { input: "", eof: 0, killed: 1 });
  const late = mock([]);
  const controller = new AbortController();
  let resolve!: (p: Proc) => void;
  const pending = new Promise<Proc>(r => { resolve = r; });
  late.spawner.spawn = () => { controller.abort(); return pending; };
  assert.equal(await agyText(late.spawner, { ...opts, signal: controller.signal }), null);
  resolve(late.proc);
  await pending;
  assert.deepEqual(late.stats, { input: "", eof: 0, killed: 1 });
});

test("agy waits for the selected agent before sending any text and aborts an active request", async () => {
  const trial = mock([], null);
  const controller = new AbortController();
  const ready = new Promise<(line: string) => void>(resolve => {
    trial.proc.onStdoutLine = callback => resolve(callback);
  });
  const pending = agyText(trial.spawner, { ...opts, signal: controller.signal });
  const receive = await ready;
  assert.equal(trial.stats.input, "");
  receive(JSON.stringify(init));
  assert.equal(JSON.parse(trial.stats.input).message.content, opts.prompt);
  assert.equal(trial.stats.eof, 1);
  controller.abort();
  receive(JSON.stringify(result));
  assert.equal(await pending, null);
  assert.equal(trial.stats.killed, 1);
});
