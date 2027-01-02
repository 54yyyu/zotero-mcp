import { AGY_TEXT_NAME } from "../../src/agent/agy-text.ts";
import type { Proc, Spawner } from "../../src/types.ts";

export const agyInit = { event: "init", init: { agent: AGY_TEXT_NAME, tools: ["view_file", "run_command"], permission_mode: "strict" } };
export const agyResult = (response: string, status = "SUCCESS") => ({ event: "result", result: { status, num_turns: 1, response } });

export function mockAgy(events: unknown[], code: number | null = 0) {
  const calls: { command: string; args: string[]; cwd?: string; env: Record<string, string> }[] = [];
  const stats = { input: "", killed: 0, eof: 0 };
  let receive = (_line: string) => {};
  const proc: Proc = {
    pid: 17, write(data) { stats.input += data; }, onStdoutLine(callback) { receive = callback; },
    onStderr() {}, endInput() { stats.eof++; }, async kill() { stats.killed++; },
    exited: code === null ? new Promise(() => {}) : Promise.resolve(code),
    // The host may report exit before the last event arrives.
    get drained() {
      return Promise.resolve().then(() => {
        for (const event of events) receive(typeof event === "string" ? event : JSON.stringify(event));
      });
    },
  };
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { PATH: "C:\\bin", GOOGLE_API_KEY: "ignore", google_genai_use_vertexai: "ignore" }; },
    async pathSearch() { return "C:\\bin\\agy.exe"; },
    async run() { throw new Error("unexpected command"); },
    async spawn(command, args, launch) { calls.push({ command, args, ...launch }); return proc; },
  };
  const data = () => JSON.parse(JSON.parse(stats.input).message.content.split("\n\n").at(-1));
  return { proc, spawner, stats, calls, data };
}
