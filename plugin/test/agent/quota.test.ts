import assert from "node:assert/strict";
import { test } from "node:test";
import { createRuntime } from "../../src/agent/index.ts";
import type { Proc, Spawner } from "../../src/types.ts";

interface Frame {
  jsonrpc: "2.0";
  id?: number;
  method?: string;
  params?: unknown;
}

test("Codex quota reads the official subscription rate limits and maps both windows", async () => {
  const frames: Frame[] = [];
  let spawned: { command: string; args: string[]; env: Record<string, string> } | undefined;
  let killed = 0;
  let onLine: (line: string) => void = () => {};
  let exit!: (code: number | null) => void;
  const exited = new Promise<number | null>((resolve) => { exit = resolve; });
  const proc: Proc = {
    pid: 1,
    write(data) {
      const frame = JSON.parse(data) as Frame;
      frames.push(frame);
      if (frame.id === undefined) return;
      const result = frame.method === "initialize" ? {} : {
        rateLimits: {
          primary: { usedPercent: 23.4, windowDurationMins: 300, resetsAt: 1_800_000_000 },
          secondary: { usedPercent: 45.4, windowDurationMins: 10080, resetsAt: 1_800_500_000 },
        },
      };
      queueMicrotask(() => onLine(JSON.stringify({ jsonrpc: "2.0", id: frame.id, result })));
    },
    onStdoutLine(cb) { onLine = cb; },
    onStderr() {},
    exited,
    async kill() { killed++; exit(null); },
  };
  const spawner: Spawner = {
    windows: true,
    async baseEnv() {
      return { PATH: "C:\\bin", SystemRoot: "C:\\Windows", OPENAI_API_KEY: "sk-openai", CODEX_API_KEY: "sk-codex", HOME: "C:\\Users\\me" };
    },
    async run(command) {
      assert.match(command, /where\.exe$/);
      return { code: 0, stdout: "C:\\bin\\codex.exe\r\n", stderr: "" };
    },
    async spawn(command, args, opts) {
      spawned = { command, args, env: opts.env };
      return proc;
    },
  };
  const runtime = createRuntime({ spawner, bridgeDir: "C:\\unused" });

  const quota = await runtime.codexQuota();

  assert.deepEqual(quota, {
    windows: [
      { window: "5h", remainingPercent: 77, resetAt: 1_800_000_000_000 },
      { window: "weekly", remainingPercent: 55, resetAt: 1_800_500_000_000 },
    ],
  });
  assert.deepEqual(frames.map((frame) => frame.method), ["initialize", "initialized", "account/rateLimits/read"]);
  assert.deepEqual(frames[0]?.params, {
    clientInfo: { name: "zotero-chat", title: "Zotero Chat", version: "1" },
    capabilities: { experimentalApi: true },
  });
  assert.deepEqual(spawned, {
    command: "C:\\bin\\codex.exe",
    args: ["app-server"],
    env: { PATH: "C:\\bin", SystemRoot: "C:\\Windows", HOME: "C:\\Users\\me" },
  });
  assert.equal(killed, 1, "the short-lived app-server is always stopped");
});

function fakeAppServer(result: unknown): { proc: Proc; killed: () => number } {
  let kills = 0;
  let onLine: (line: string) => void = () => {};
  let exit!: (code: number | null) => void;
  const exited = new Promise<number | null>((resolve) => { exit = resolve; });
  return {
    proc: {
      pid: 2,
      write(data) {
        const frame = JSON.parse(data) as Frame;
        if (frame.id === undefined) return;
        queueMicrotask(() => onLine(JSON.stringify({ jsonrpc: "2.0", id: frame.id, result: frame.method === "initialize" ? {} : result })));
      },
      onStdoutLine(cb) { onLine = cb; },
      onStderr() {},
      exited,
      async kill() { kills++; exit(null); },
    },
    killed: () => kills,
  };
}

test("Codex quota uses the installed bundled Codex when the system CLI is older", async () => {
  const server = fakeAppServer({ rateLimits: {
    primary: { usedPercent: 20, windowDurationMins: 300, resetsAt: 1_800_000_000 },
    secondary: { usedPercent: 40, windowDurationMins: 10080, resetsAt: 1_800_500_000 },
  } });
  let spawned: { command: string; args: string[] } | undefined;
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { PATH: "C:\\bin", SystemRoot: "C:\\Windows" }; },
    async run(command, args) {
      if (/where\.exe$/.test(command)) {
        const name = args[0];
        if (name === "node") return { code: 0, stdout: "C:\\bin\\node.exe\r\n", stderr: "" };
        if (name === "codex") return { code: 0, stdout: "C:\\bin\\codex.exe\r\n", stderr: "" };
      }
      if (command === "C:\\bin\\node.exe" && args[0] === "-e") {
        const script = args[1]!;
        if (script.includes("'node_modules'")) return { code: 0, stdout: JSON.stringify({ version: "2.1.1", entry: "C:\\bridge\\codex-acp.js" }), stderr: "" };
        if (script.includes("@openai/codex/package.json")) return { code: 0, stdout: JSON.stringify({ version: "0.85.0", codex: "C:\\bridge\\codex.js" }), stderr: "" };
      }
      if (command === "C:\\bin\\codex.exe" && args[0] === "--version") return { code: 0, stdout: "codex-cli 0.80.0\n", stderr: "" };
      throw new Error(`unexpected process: ${command} ${args.join(" ")}`);
    },
    async spawn(command, args) { spawned = { command, args }; return server.proc; },
  };
  const runtime = createRuntime({ spawner, bridgeDir: "C:\\bridge" });

  const quota = await runtime.codexQuota();

  assert.equal(quota.windows[0]?.remainingPercent, 80);
  assert.deepEqual(spawned, { command: "C:\\bin\\node.exe", args: ["C:\\bridge\\codex.js", "app-server"] });
  assert.equal(server.killed(), 1);
});

test("Codex quota honors an explicit CODEX_PATH before probing other installations", async () => {
  const server = fakeAppServer({ rateLimits: {
    primary: { usedPercent: 20, windowDurationMins: 300, resetsAt: 1_800_000_000 },
    secondary: { usedPercent: 40, windowDurationMins: 10080, resetsAt: 1_800_500_000 },
  } });
  let spawned: { command: string; args: string[] } | undefined;
  let runs = 0;
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { PATH: "C:\\bin", SystemRoot: "C:\\Windows", CODEX_PATH: "C:\\chosen\\codex.exe" }; },
    async run() { runs++; return { code: 0, stdout: "C:\\bin\\codex.exe\r\n", stderr: "" }; },
    async spawn(command, args) { spawned = { command, args }; return server.proc; },
  };
  const runtime = createRuntime({ spawner, bridgeDir: "C:\\bridge" });

  await runtime.codexQuota();

  assert.deepEqual(spawned, { command: "C:\\chosen\\codex.exe", args: ["app-server"] });
  assert.equal(runs, 0, "an explicit executable needs no PATH lookup or version probe");
});

test("Codex quota rejects duplicate or unrecognized windows", async () => {
  const server = fakeAppServer({ rateLimits: {
    primary: { usedPercent: 20, windowDurationMins: 300, resetsAt: 1_800_000_000 },
    secondary: { usedPercent: 40, windowDurationMins: 300, resetsAt: 1_800_500_000 },
  } });
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { PATH: "C:\\bin", SystemRoot: "C:\\Windows", CODEX_PATH: "C:\\chosen\\codex.exe" }; },
    async run() { throw new Error("unexpected probe"); },
    async spawn() { return server.proc; },
  };
  const runtime = createRuntime({ spawner, bridgeDir: "C:\\bridge" });

  await assert.rejects(runtime.codexQuota(), /both quota windows/);
  assert.equal(server.killed(), 1);
});
