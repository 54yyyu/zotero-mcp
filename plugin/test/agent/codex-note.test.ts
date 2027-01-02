import assert from "node:assert/strict";
import { test } from "node:test";
import { codexNote } from "../../src/agent/codex-note.ts";
import type { Proc, Spawner } from "../../src/types.ts";

const opts = {
  auth: "subscription" as const, env: { OpenAI_API_Key: "ignored" }, cwd: "C:\\笔记", model: "gpt-6-luna[high]",
  prompt: "学术图表📊".repeat(5000) + "\nend-of-answer", timeoutMs: 1000,
};
const answer = { type: "item.completed", item: { type: "agent_message", text: "  整理后的笔记  ", phase: "final_answer" } };
const done = { type: "turn.completed" };

function mock(events: unknown[], code: number | null = 0) {
  const calls: { command: string; args: string[]; cwd?: string; env: Record<string, string> }[] = [];
  let receive = (_line: string) => {};
  const stats = { input: "", killed: 0, eof: 0 };
  const proc: Proc = {
    pid: 42, write(data) { stats.input += data; }, onStdoutLine(cb) { receive = cb; }, onStderr() {},
    endInput() { stats.eof++; }, async kill() { stats.killed++; },
    exited: code === null ? new Promise(() => {}) : Promise.resolve(code),
    // Emulate Gecko observing exit first.
    get drained() {
      return Promise.resolve().then(() => { for (const event of events) receive(typeof event === "string" ? event : JSON.stringify(event)); });
    },
  };
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { OPENAI_API_KEY: "parent", codex_api_key: "parent", PATH: "C:\\bin" }; },
    async pathSearch() { return "C:\\bin\\codex.exe"; },
    async run() { throw new Error("unexpected command"); },
    async spawn(command, args, launch) { calls.push({ command, args, ...launch }); return proc; },
  };
  return { calls, stats, spawner, proc };
}

test("one ephemeral Codex turn gets the full prompt on stdin and uses the selected model", async () => {
  const { spawner, calls, stats } = mock([
    { type: "thread.started" }, { type: "turn.started" }, { type: "error", message: "Reconnecting... 2/5" },
    { type: "item.completed", item: { type: "reasoning", text: "not the answer" } },
    { type: "item.completed", item: { type: "agent_message", text: "progress", phase: "commentary" } }, answer, done,
  ]);
  assert.equal(await codexNote(spawner, opts), "整理后的笔记");
  assert.equal(calls.length, 1);
  const { command, args, env, cwd } = calls[0]!;
  assert.equal(command, "C:\\bin\\codex.exe");
  assert.equal(cwd, opts.cwd);
  assert.equal(Object.keys(env).some((k) => /api_key/i.test(k)), false);
  assert.deepEqual(stats, { input: opts.prompt, eof: 1, killed: 0 });
  assert.equal(args[0], "exec");
  assert.ok(args.includes("features.respect_system_proxy=true"));
  assert.equal(args.at(-1), "-");
  assert.equal(args[args.indexOf("--model") + 1], "gpt-6-luna");
  assert.equal(args[args.indexOf("--sandbox") + 1], "read-only");
  assert.ok(!args.join(" ").includes("学术图表"));
  for (const flag of ["--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--json", "web_search=disabled", "shell_tool", "mcp_servers={}"]) assert.ok(args.includes(flag));
});

test("API mode uses only the supplied key and never falls back to shell credentials", async () => {
  const { spawner, calls } = mock([answer, done]);
  assert.equal(await codexNote(spawner, { ...opts, auth: "api-key", env: {} }), null);
  assert.equal(calls.length, 0);
  const env = { OPENAI_API_KEY: "saved-key" };
  assert.equal(await codexNote(spawner, { ...opts, auth: "api-key", env }), "整理后的笔记");
  assert.equal(calls[0]!.env.CODEX_API_KEY, "saved-key");
  assert.equal(calls[0]!.env.OPENAI_API_KEY, undefined);
  assert.ok(!calls[0]!.args.join(" ").includes("saved-key"));
});

test("quota errors, partial output, tools, bad JSON and unsuccessful exits all fall back without retry", async () => {
  const tool = { type: "item.started", item: { type: "command_execution" } };
  for (const events of [
    [{ type: "error", message: "quota" }, answer, done], [answer, { type: "turn.failed" }], [answer], [done],
    [tool, answer, done], ["unparseable", answer, done], [answer, answer, done],
  ]) {
    const { spawner, calls } = mock(events);
    assert.equal(await codexNote(spawner, opts), null);
    assert.equal(calls.length, 1);
  }
  assert.equal(await codexNote(mock([answer, done], 1).spawner, opts), null);
});

test("a timeout stops the child, including a child whose spawn resolves late", async () => {
  const timeout = { ...opts, timeoutMs: 10 };
  const hanging = mock([], null);
  assert.equal(await codexNote(hanging.spawner, timeout), null);
  assert.equal(hanging.stats.killed, 1);
  const late = mock([]);
  let resolve!: (p: Proc) => void;
  const promise = new Promise<Proc>((r) => { resolve = r; });
  late.spawner.spawn = () => promise;
  assert.equal(await codexNote(late.spawner, timeout), null);
  resolve(late.proc);
  await promise;
  assert.deepEqual(late.stats, { input: "", eof: 0, killed: 1 });
});

test("closing a temporary window cancels Codex, including during spawn", async () => {
  const early = mock([]);
  assert.equal(await codexNote(early.spawner, { ...opts, signal: AbortSignal.abort() }), null);
  assert.equal(early.calls.length, 0);

  const started = mock([], null);
  const run = new AbortController();
  const pending = codexNote(started.spawner, { ...opts, signal: run.signal });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(started.stats.eof, 1);
  run.abort();
  assert.equal(await pending, null);
  assert.equal(started.stats.killed, 1);

  const late = mock([]);
  const cancel = new AbortController();
  let release!: (proc: Proc) => void;
  late.spawner.spawn = () => new Promise(resolve => { release = resolve; });
  const waiting = codexNote(late.spawner, { ...opts, signal: cancel.signal });
  await new Promise(resolve => setImmediate(resolve));
  cancel.abort();
  assert.equal(await waiting, null);
  release(late.proc);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(late.stats, { input: "", eof: 0, killed: 1 });
});
