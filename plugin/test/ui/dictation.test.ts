import assert from "node:assert/strict";
import { test } from "node:test";
import { createDictation, WINDOWS_DICTATION } from "../../src/zotero/dictation.ts";
import type { Proc, Spawner } from "../../src/types.ts";

function fixture() {
  const processes: { writes: string[]; line(s: string): void; exit(code: number): void; killed: boolean }[] = [];
  const spawner: Spawner = {
    async baseEnv() { return { SystemRoot: "C:\\Windows" }; },
    async run() { throw new Error("unexpected run"); },
    async spawn(exe, args) {
      assert.ok(exe.endsWith("powershell.exe"));
      assert.equal(args.at(-1), WINDOWS_DICTATION);
      let resolve!: (code: number) => void;
      const promise = new Promise<number>(done => { resolve = done; });
      const p = { writes: [] as string[], killed: false, exit: resolve, line: (_s: string) => {} };
      processes.push(p);
      return {
        pid: processes.length, exited: promise, async kill() { p.killed = true; resolve(1); }, onStderr() {},
        onStdoutLine(cb) { p.line = cb; },
        write(data) { p.writes.push(data); },
      } satisfies Proc;
    },
  };
  return { mic: createDictation(spawner), processes };
}
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
const unexpected = () => assert.fail("unexpected callback");

test("loading a grammar never selects a device, and repeated warm requests share a process", async () => {
  const { mic, processes } = fixture();
  mic.warm(); mic.warm();
  await tick();
  const p = processes[0]!;
  p.line("warm\r"); mic.warm();
  assert.equal(processes.length, 1);
  assert.deepEqual(p.writes, []);
  assert.match(WINDOWS_DICTATION, /if \(command != "start"\) continue;\s*input\.SetInputToDefaultAudioDevice\(\);/);
  assert.match(WINDOWS_DICTATION, /input\.SetInputToNull\(\);\s*Console\.WriteLine\("done"\)/);
  mic.close();
  assert.ok(p.killed);
});

test("warm speech engine waits for the final phrase after stop, then accepts a second click", async () => {
  const { mic, processes } = fixture();
  const result: string[] = [];
  mic.warm(); await tick();
  const p = processes[0]!;
  p.line("warm");
  for (let i = 0; i < 2; i++) {
    const run = mic.dictate(() => result.push("ready"), text => result.push(text));
    p.line("ready\r"); p.line("text 你好\r");
    run.stop(); run.stop();
    p.line("text 世界"); p.line("done");
    await run.done;
    run.stop();
  }
  assert.deepEqual(p.writes, ["start\n", "stop\n", "start\n", "stop\n"]);
  assert.deepEqual(result, ["ready", "你好", "世界", "ready", "你好", "世界"]);
  assert.equal(processes.length, 1);
  mic.close();
});

test("closing or stopping during startup never queues a later microphone start", async () => {
  const { mic, processes } = fixture();
  const run = mic.dictate(unexpected, unexpected);
  run.stop(); await run.done;
  assert.equal(processes.length, 0);
  const next = mic.dictate(unexpected, unexpected);
  await tick();
  const p = processes[0]!;
  assert.deepEqual(p.writes, []);
  next.stop();
  p.line("warm");
  await next.done;
  assert.ok(p.killed);
  assert.deepEqual(p.writes, []);
});

test("a new chat cannot receive any late phrase from its predecessor", async () => {
  const { mic, processes } = fixture();
  const a = mic.dictate(() => {}, unexpected);
  await tick();
  const p = processes[0]!;
  p.line("warm"); p.line("ready"); a.stop();
  const b = mic.dictate(unexpected, unexpected);
  await a.done; await tick();
  p.line("text 上个问题"); p.line("done");
  assert.ok(p.killed);
  assert.deepEqual(processes[1]!.writes, []);
  mic.close();
  await b.done;
  assert.ok(processes[1]!.killed);
});

test("a failed recognizer is replaced on the next click", async () => {
  const { mic, processes } = fixture();
  const a = mic.dictate(unexpected, unexpected);
  await tick();
  processes[0]!.exit(1);
  await assert.rejects(a.done, /dictation failed/);
  const b = mic.dictate(() => {}, unexpected);
  await tick();
  const p = processes[1]!;
  p.line("warm"); p.line("ready"); p.line("done");
  await b.done;
  assert.deepEqual(p.writes, ["start\n"]);
  mic.close();
});
