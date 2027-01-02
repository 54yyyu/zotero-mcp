import assert from "node:assert/strict";
import { test } from "node:test";
import type { AgentSession, ChatEvent, ContextChip, PromptInput, SideQuestion, Spawner, StartOpts } from "../../src/types.ts";
import { askSide } from "../../src/zotero/side-question.ts";
import type { LockedOptions } from "../../src/zotero/note-polish.ts";
import { agyInit, agyResult, mockAgy } from "../agent/mock-agy.ts";

const request: SideQuestion = {
  backend: "codex", model: "gpt-test", context: "A selected sentence.", question: "Why?",
  history: [{ question: "What?", answer: "Earlier explanation." }],
};

const chip = { auto: false, pinned: false, ref: { libraryID: 1, itemKey: "private-key" } };
const attachments: ContextChip[] = [
  { ...chip, kind: "file", id: "private-id", label: "C:\\private\\论文.pdf", text: "Text from the PDF" },
  { ...chip, kind: "image", id: "2", label: "/private/chart.png", image: { mime: "image/png", data: "first-image" } },
  { ...chip, kind: "selection", id: "3", label: "p.3", text: "Reading selection" },
  { ...chip, kind: "area", id: "4", label: "Fig. 2", image: { mime: "image/png", data: "second-image" } },
];
const sources = [
  { label: "论文.pdf", text: "Text from the PDF" }, { label: "chart.png", image: 1 },
  { label: "p.3", text: "Reading selection" }, { label: "Fig. 2", image: 2 },
];

test("Codex takes only temporary PNGs on argv and quoted sources on stdin, then removes the PNGs", async () => {
  const paths = ["C:\\Temp files\\one.png", "C:\\Temp files\\two.png"];
  let cleaned = 0, calls = 0, prompt = "";
  const spawner: Spawner = {
    windows: true,
    async baseEnv() { return { CODEX_PATH: "C:\\bin\\codex.exe" }; },
    async run() { throw Error("Unexpected subprocess"); },
    async spawn(_, args) {
      calls++;
      assert.deepEqual(args.flatMap((arg, i) => arg === "--image" ? [args[i + 1]] : []), paths);
      assert.doesNotMatch(args.join(" "), /private|论文|chart|first-image|second-image|Reading selection/);
      assert.equal(args.at(-1), "-");
      return {
        pid: 1, exited: Promise.resolve(0), drained: Promise.resolve(),
        write(data) { prompt += data; }, endInput() {}, onStderr() {}, async kill() {},
        onStdoutLine(cb) {
          cb(JSON.stringify({ type: "item.completed", item: { type: "agent_message", text: "Chart summary" } }));
          cb(JSON.stringify({ type: "turn.completed" }));
        },
      };
    },
  };
  const answer = await askSide({ ...request, question: "", attachments }, new AbortController().signal, true, async () => ({
    runtime: { async start() { throw Error("No ACP session"); } }, spawner, auth: "subscription", cwd: "/temporary", env: {},
    async stageImages(images) {
      assert.deepEqual(images, [attachments[1]!.image, attachments[3]!.image]);
      return { paths, async cleanup() { cleaned++; } };
    },
  }));
  assert.equal(answer, "Chart summary");
  assert.equal(calls, 1);
  assert.equal(cleaned, 1);
  assert.deepEqual(JSON.parse(prompt.split("\n\n").at(-1)!), {
    context: request.context, history: request.history, question: "", attachments: sources,
  });
});

test("failed, partial and cancelled Codex attachment requests clean up without silently dropping images", async () => {
  for (const mode of ["partial", "delimiter", "abort", "failure", "timeout"]) {
    const controller = new AbortController();
    let cleaned = 0, calls = 0;
    const mock = mockAgy([], null);
    const result = askSide({ ...request, attachments }, controller.signal, true, async () => ({
      runtime: { async start() { throw Error("No ACP session"); } }, auth: "subscription", cwd: "/tmp", env: {}, timeoutMs: 30,
      spawner: {
        ...mock.spawner, async baseEnv() { return { CODEX_PATH: "codex" }; },
        async spawn() {
          calls++;
          if (mode === "failure") throw Error("private diagnostic");
          return mock.proc;
        },
      },
      async stageImages() {
        if (mode === "abort") controller.abort();
        const paths = mode === "partial" ? ["one.png"] : ["one.png", mode === "delimiter" ? "foo,bar.png" : "two.png"];
        return { paths, async cleanup() { cleaned++; } };
      },
    }));
    await assert.rejects(result, { message: mode === "abort" ? "side.cancelled" : "side.failed" });
    assert.equal(calls, mode === "failure" || mode === "timeout" ? 1 : 0, mode);
    assert.equal(cleaned, 1, mode);
  }
});

test("Antigravity accepts document text but refuses images before submitting a text-only request", async () => {
  const agy = mockAgy([agyInit, agyResult("Done")]);
  const options = async (): Promise<LockedOptions> => ({
    runtime: { async start() { throw Error("No ACP session"); } }, spawner: agy.spawner, auth: "subscription", cwd: "/tmp", env: {},
  });
  const req = { ...request, backend: "antigravity", attachments } as const;
  const signal = new AbortController().signal;
  await assert.rejects(askSide(req, signal, true, options), { message: "side.noImages" });
  assert.equal(agy.calls.length, 0);
  assert.equal(await askSide({ ...req, attachments: attachments.slice(0, 1) }, signal, true, options), "Done");
  assert.deepEqual(agy.data().attachments, sources.slice(0, 1));
});

test("locked ACP sends each picture in a native image block only after the bridge advertises image support", async () => {
  for (const supportsImages of [true, false]) {
    const inputs: PromptInput[] = [];
    let closed = false, receive!: (event: ChatEvent) => void;
    const session: Partial<AgentSession> = {
      supportsImages, currentModel: () => request.model, efforts: () => [],
      on(cb) { receive = cb; return () => {}; },
      async prompt(input) {
        inputs.push(input);
        receive({ t: "text", turn: "t", delta: "Answer" });
        receive({ t: "turn_end", turn: "t", stop: "end_turn" });
      },
      async close() { closed = true; },
    };
    const result = askSide({ ...request, backend: "claude-code", attachments }, new AbortController().signal, true, async () => ({
      runtime: { async start() { return session as AgentSession; } }, spawner: {} as Spawner, auth: "api-key", cwd: "/tmp", env: {},
    }));
    if (supportsImages) {
      assert.equal(await result, "Answer");
      assert.deepEqual(inputs[0]!.images, [attachments[1]!.image, attachments[3]!.image]);
      assert.deepEqual(JSON.parse(inputs[0]!.text).attachments, sources);
    } else {
      await assert.rejects(result, { message: "side.noImages" });
      assert.equal(inputs.length, 0);
    }
    assert.ok(closed);
  }
});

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
