import assert from "node:assert/strict";
import { test } from "node:test";
import type { AgentSession, ChatEvent, SideQuestion, Spawner, StartOpts } from "../../src/types.ts";
import { askSide } from "../../src/zotero/side-question.ts";
import type { LockedOptions } from "../../src/zotero/note-polish.ts";
import { agyInit, agyResult, mockAgy } from "../agent/mock-agy.ts";

const request: SideQuestion = {
  backend: "codex", model: "gpt-test", context: "A selected sentence.", question: "Why?",
  history: [{ question: "What?", answer: "Earlier explanation." }],
};

test("Codex uses a new ephemeral invocation with the selected source and recent side turns only", async () => {
  const prompts: string[] = [];
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { CODEX_PATH: "C:\\bin\\codex.exe", OPENAI_API_KEY: "ignored" }; },
    async run() { throw Error("Unexpected subprocess"); },
    async spawn(command, args, options) {
      assert.equal(command, "C:\\bin\\codex.exe");
      assert.equal(options.env.OPENAI_API_KEY, undefined);
      assert.equal(options.cwd, "/temporary");
      assert.equal(args[0], "exec");
      for (const flag of ["--ephemeral", "history.persistence=none", "mcp_servers={}", "features.respect_system_proxy=true", "gpt-test"]) {
        assert.ok(args.includes(flag));
      }
      assert.ok(!args.includes("resume"));
      return {
        pid: 1, exited: Promise.resolve(0), drained: Promise.resolve(),
        write(data) { prompts.push(data); }, endInput() {}, onStderr() {}, async kill() {},
        onStdoutLine(cb) {
          cb(JSON.stringify({ type: "item.completed", item: { type: "agent_message", text: "Side answer" } }));
          cb(JSON.stringify({ type: "turn.completed" }));
        },
      };
    },
  };
  const prepare = async (): Promise<LockedOptions> => ({
    runtime: { async start() { throw Error("No ACP session"); } }, spawner, auth: "subscription", cwd: "/temporary", env: {},
  });
  const first = { ...request, history: [] };
  const next = {
    ...request, history: [{ question: "stale", answer: "x".repeat(24_000) }, ...request.history],
    secret: "not part of the side question",
  };
  for (const r of [first, next]) {
    assert.equal(await askSide(r, new AbortController().signal, true, prepare), "Side answer");
  }
  assert.deepEqual(prompts.map(p => JSON.parse(p.split("\n\n").at(-1)!)), [[], request.history].map(history => ({
    context: request.context, history, question: request.question,
  })));
});

test("Antigravity uses a separate CLI for each follow-up and passes only the popup context and turns", async () => {
  const signal = new AbortController().signal;
  const source = { ...request, backend: "antigravity", model: "gemini-3.5-flash", secret: "main chat" } as const;
  const history: SideQuestion["history"] = [];
  let starts = 0;
  for (const [question, response] of [["What?", "Earlier explanation."], ["Why?", "Follow-up answer."]] as const) {
    const agy = mockAgy([agyInit, agyResult(response)]);
    const answer = await askSide({ ...source, history, question }, signal, true, async () => ({
      runtime: { async start() { starts++; throw Error("Unexpected ACP session"); } },
      spawner: agy.spawner, auth: "subscription", cwd: "/temporary", env: {},
    }));
    assert.equal(answer, response);
    assert.deepEqual(agy.data(), { context: request.context, history, question });
    assert.equal(agy.calls.length, 1);
    assert.ok(agy.calls[0]!.args.includes(source.model));
    history.push({ question, answer });
  }
  assert.equal(starts, 0);
});

test("Antigravity hides failed side responses and cannot switch to API-key billing or the main agent", async () => {
  const source = { ...request, backend: "antigravity", model: "gemini-3.5-flash" } as const;
  let starts = 0;
  for (const auth of ["subscription", "api-key"] as const) {
    const agy = mockAgy([agyInit, agyResult("provider diagnostics", "ERROR")]);
    const answer = askSide(source, new AbortController().signal, true, async () => ({
      runtime: { async start() { starts++; throw Error("Unexpected ACP session"); } },
      spawner: agy.spawner, auth, cwd: "/temporary", env: {},
    }));
    await assert.rejects(answer, { message: "side.failed" });
    assert.equal(agy.calls.length, auth === "subscription" ? 1 : 0);
  }
  assert.equal(starts, 0);
});

test("unsupported backends, a missing login and cancelled requests never reach an agent", async () => {
  let attempts = 0;
  const prepare = async () => { attempts++; throw Error("secret diagnostics"); };
  const signal = new AbortController().signal;
  for (const backend of ["custom", "opencode", "pi"] as const) {
    await assert.rejects(askSide({ ...request, backend }, signal, true, prepare), { message: "side.unsupported" });
  }
  await assert.rejects(askSide(request, AbortSignal.abort(), true, prepare), { message: "side.cancelled" });
  assert.equal(attempts, 0);
  await assert.rejects(askSide(request, signal, true, async () => null), { message: "side.failed" });
  await assert.rejects(askSide(request, signal, true, prepare), { message: "side.failed" });
});

test("Claude and pi start fresh locked sessions, unsubscribe and close on completion or cancellation", async () => {
  for (const backend of ["claude-code", "pi"] as const) {
    for (const cancel of [true, false]) {
      const controller = new AbortController();
      let closed = false, unsubscribed = false;
      let receive!: (event: ChatEvent) => void;
      const session: Partial<AgentSession> = {
        efforts: () => [],
        currentModel: () => "example",
        on(cb) { receive = cb; return () => { unsubscribed = true; }; },
        async prompt({ text }) {
          assert.equal(JSON.parse(text).question, request.question);
          receive({ t: "text", turn: "t", delta: "Result" });
          if (cancel) {
            controller.abort();
            return new Promise<void>(() => {});
          }
          receive({ t: "turn_end", turn: "t", stop: "end_turn" });
        },
        async close() { closed = true; },
      };
      const start = async (opts: StartOpts) => {
        assert.ok(opts.locked && opts.ephemeral && !opts.resumeSessionId);
        assert.equal(opts.backend, backend);
        return session as AgentSession;
      };
      const answer = askSide({ ...request, backend, model: "example" }, controller.signal, false, async () => ({
        runtime: { start }, spawner: {} as Spawner, cwd: "/temporary", auth: "subscription", env: {},
      }));
      if (cancel) await assert.rejects(answer, { message: "side.cancelled" });
      else assert.equal(await answer, "Result");
      assert.ok(closed && unsubscribed);
    }
  }
});
