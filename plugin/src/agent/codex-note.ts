// One ephemeral CLI turn for a note or a side question. The ACP bridge persists even a "locked" Codex session.
// Never put the question, answer or API key on the command line.
import type { Proc, Spawner } from "../types.ts";
import { BACKENDS, findCli } from "./backends.ts";
import { bridgeEnv } from "./env.ts";

interface CodexNoteOpts {
  cwd: string;
  auth: "subscription" | "api-key";
  env: Record<string, string>;
  model?: string;
  prompt: string;
  /** Only generated names of private temporary PNGs. Never pass source file paths or base64. */
  imagePaths?: string[];
  timeoutMs: number;
  signal?: AbortSignal;
}

export async function codexNote(spawner: Spawner, opts: CodexNoteOpts): Promise<string | null> {
  if (opts.signal?.aborted) return null;
  // Codex splits --image at commas. A single staged name must never select extra files.
  if (opts.imagePaths?.some(path => !path || path.includes(","))) return null;
  const model = opts.model?.replace(/\[[^\]]+\]$/, ""); // legacy ACP ids may include the reasoning level
  if ((model && !/^[a-z0-9][a-z0-9._:/-]*$/i.test(model)) || !opts.prompt.trim()) return null;
  let child: Proc | undefined;
  let expired = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  async function run(): Promise<string | null> {
    const env = bridgeEnv(await spawner.baseEnv(), { extra: opts.env });
    for (const key of Object.keys(env)) if (BACKENDS.codex.apiKeyVars.includes(key.toUpperCase())) delete env[key];
    if (opts.auth === "api-key") {
      const key = opts.env.OPENAI_API_KEY || opts.env.CODEX_API_KEY;
      if (!key) return null;
      env.CODEX_API_KEY = key; // codex exec's explicit key, never a different key from the login shell
    }
    const cli = env.CODEX_PATH || await findCli(spawner, env, BACKENDS.codex);
    if (!cli || expired) return null;
    const args = [
      "exec", "--ephemeral", "--json", "--skip-git-repo-check",
      ...(opts.imagePaths ?? []).flatMap(path => ["--image", path]),
      "--sandbox", "read-only", "--ignore-user-config",
      // A clean config still needs the Windows user's network route, just like their main chat.
      ...(spawner.windows ? ["-c", "features.respect_system_proxy=true"] : []),
      ...["shell_tool", "unified_exec", "apps", "plugins", "hooks", "memories", "multi_agent", "view_image", "image_generation", "goals"]
        .flatMap((flag) => ["--disable", flag]),
      "-c", "mcp_servers={}", "-c", "web_search=disabled", "-c", "approval_policy=never",
      "-c", "history.persistence=none", "-c", "project_doc_max_bytes=0", "-c", "model_reasoning_effort=low",
      ...(model ? ["--model", model] : []), "-",
    ];
    child = await spawner.spawn(cli, args, { cwd: opts.cwd, env });
    if (expired || !child.endInput) { void child.kill().catch(() => {}); return null; }
    let answer = "", complete = false, failed = false;
    child.onStderr(() => {}); // diagnostics never become the note
    child.onStdoutLine((line) => {
      if (!line.trim() || failed) return;
      try {
        const event = JSON.parse(line);
        if (event.type === "turn.completed") complete = true;
        else if (event.type === "turn.failed" || (event.type === "error" && !/^Reconnecting\b/.test(event.message ?? ""))) failed = true;
        else if (event.type.startsWith("item.")) {
          const item = event.item;
          if (item.type === "reasoning") return;
          if (item.type !== "agent_message") failed = true; // discard turns involving a tool
          else if (event.type === "item.completed" && (!item.phase || item.phase === "final_answer")) {
            if (answer || typeof item.text !== "string") failed = true;
            else answer = item.text.trim();
          }
        }
      } catch { failed = true; }
    });
    child.write(opts.prompt);
    child.endInput();
    const code = await child.exited;
    await child.drained; // Gecko can observe process exit before the final JSON line arrives
    return code === 0 && complete && !failed && answer ? answer : null;
  }

  let stop!: () => void;
  const stopped = new Promise<null>((resolve) => {
    stop = () => {
      if (expired) return;
      expired = true;
      void child?.kill().catch(() => {});
      resolve(null);
    };
    timer = setTimeout(stop, opts.timeoutMs);
    opts.signal?.addEventListener("abort", stop, { once: true });
  });
  try {
    return await Promise.race([run(), stopped]);
  } catch {
    void child?.kill().catch(() => {});
    return null;
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener("abort", stop);
  }
}
