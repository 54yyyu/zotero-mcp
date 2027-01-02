// createRuntime: detect which backends can run here, and start a session on one.
// Process spawning is injected (Spawner); this file has no node:*, DOM or Zotero imports.
import type { AgentRuntime, AgentSession, BackendId, BackendStatus, Catalog, CustomAgentConfig, Spawner, StartOpts } from "../types.ts";
import { readCustomAgent } from "../custom-agent.ts";
import { AcpClient } from "./acp.ts";
import { BACKENDS, BACKEND_IDS, backendOf, findClaudeExecutable, findCli, isNative, probeLogin, type BackendSpec } from "./backends.ts";
import { ensureBridge, locateBridge, locateBundledCodex, systemCodexForChats } from "./bridges.ts";
import { bridgeEnv, dirnameOf, findBinary, nodeEval, stripApiKeys, withPathFirst } from "./env.ts";
import { AcpAgentSession } from "./session.ts";
import { applyClaudeProfile, type ClaudeProfile } from "./claude-profile.ts";
import { t } from "../i18n.ts";

export interface RuntimeOpts {
  spawner: Spawner;
  /** Where bridges are installed (`npm install --prefix`): the plugin's data dir. */
  bridgeDir: string;
  /** Use this `node` instead of the one on the login PATH. */
  nodePath?: string;
  /** Bound on the handshake requests (ms). Default 30 000. */
  initTimeoutMs?: number;
  /** Progress text while a bridge installs ("Installing @agentclientprotocol/claude-agent-acp@0.85.1…"). */
  onProgress?: (message: string) => void;
  /** Read at each launch so a changed command never reuses the old catalog. */
  customAgent?: () => CustomAgentConfig | undefined;
  claudeProfile?: () => Promise<ClaudeProfile | undefined>;
}

const nodeMissing = () => t("agent.nodeMissing");

/**
 * Remove a probe's temp workspace, and the empty project folder Claude Code makes for it under ~/.claude/projects
 * (its name is the real path with every non-alphanumeric turned into "-"). rmdir only removes empty folders, so a
 * folder holding anything is never touched.
 */
export const CATALOG_CLEANUP = 'real=$(cd "$1" && pwd -P); d="$HOME/.claude/projects/$(printf %s "$real" | sed "s/[^A-Za-z0-9]/-/g")"; rmdir "$d/memory" "$d" 2>/dev/null; rm -rf "$1"';

/**
 * What locks a bridge down (StartOpts.locked), beyond session/new's _meta (session.ts). Claude: no thinking, and the model
 * from the start (the bridge then skips its own setModel; a switch after session/new rebuilds Claude Code, measured 2.25 s).
 * Codex: config overrides (codex-acp hands CODEX_CONFIG to thread/start). pi: pi-acp starts PI_ACP_PI_COMMAND, here a
 * script in the session's folder that runs the user's pi without tools, extensions, skills, templates or context files, and
 * keeps no session. OpenCode: a config (OPENCODE_CONFIG_CONTENT, laid over the user's) that denies every tool but read, glob
 * and grep, and anything outside the session's own empty folder; no Claude Code files (CLAUDE.md, .claude/skills). Denying
 * every tool would be tidier, but OpenCode Zen's free models then refuse the request ("Free usage limit reached", measured on
 * 1.19.5). (codex-acp cannot make a thread ephemeral: Codex keeps its usual session file; OpenCode keeps its too.)
 */
export const OPENCODE_LOCKED = JSON.stringify({ permission: Object.fromEntries(
  ["edit", "bash", "webfetch", "websearch", "task", "skill", "todowrite", "question", "external_directory"].map((k) => [k, "deny"])) });

async function lockedEnv(spawner: Spawner, env: Record<string, string>, spec: BackendSpec, { cwd, model }: StartOpts): Promise<Record<string, string>> {
  if (spec.id === "claude-code") return { MAX_THINKING_TOKENS: "0", ...(model ? { ANTHROPIC_MODEL: model } : {}) };
  if (spec.id === "codex") return { CODEX_CONFIG: JSON.stringify({ sandbox_mode: "read-only", approval_policy: "never", web_search: "disabled" }) };
  if (spec.id === "opencode") return { OPENCODE_CONFIG_CONTENT: OPENCODE_LOCKED, OPENCODE_DISABLE_CLAUDE_CODE: "1" };
  if (spawner.windows) throw new Error(t("agent.piWindows"));
  const pi = await findCli(spawner, env, spec);
  if (!pi) throw new Error(t(spec.cli!.hint));
  const script = `${cwd}/pi-locked.sh`;
  const q = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;
  const body = `#!/bin/sh\nexec ${q(pi)} --no-tools --no-extensions --no-skills --no-prompt-templates --no-context-files --no-session "$@"\n`;
  const r = await spawner.run("/bin/sh", ["-c", 'printf "%s" "$2" > "$1" && chmod 700 "$1"', "sh", script, body], { env, timeoutMs: 10_000 });
  if (r.code !== 0) throw new Error(`could not prepare pi for translation: ${r.stderr.trim() || "write failed"}`);
  return { PI_ACP_PI_COMMAND: script };
}

/**
 * What a chat's own session says its backend offers, so that nothing has to be started just to ask. The lists are the
 * session's. The agent's own defaults are only what the session shows when nothing was chosen for it: a session started
 * with a model, mode or effort of the user's (or resumed) keeps what `prev` knew.
 */
export function catalogOf(session: AgentSession, o: Pick<StartOpts, "model" | "mode" | "effort" | "resumeSessionId">, prev?: Catalog): Catalog {
  const fresh = !o.resumeSessionId;
  const model = session.defaultModel() ?? prev?.model;
  const mode = fresh && !o.mode ? session.currentMode() : prev?.mode;
  const effort = fresh && !o.model && !o.effort ? session.currentEffort() : prev?.effort;
  return { models: session.models(), modes: session.modes(), efforts: session.efforts(), ...(model ? { model } : {}), ...(mode ? { mode } : {}), ...(effort ? { effort } : {}) };
}

export function createRuntime(opts: RuntimeOpts): AgentRuntime {
  const { spawner, bridgeDir } = opts;

  async function customCommand(config: CustomAgentConfig, env: Record<string, string>, verify = false): Promise<string> {
    if (!verify && /^(?:\/|[A-Za-z]:[\\/]|\\\\)/.test(config.command)) return config.command;
    const found = await findBinary(spawner, env, config.command);
    if (!found) throw new Error(t("agent.custom.notFound"));
    return found;
  }

  async function resolveNode(env: Record<string, string>): Promise<string | null> {
    return opts.nodePath ?? (await findBinary(spawner, env, "node"));
  }

  const catalogs = new Map<BackendId, Promise<Catalog>>();

  /** A short-lived session in a temp workspace, read and closed. Nothing is left running; Claude is asked not to keep the session, the others cannot be. */
  async function probeCatalog(id: BackendId): Promise<Catalog> {
    const env = await spawner.baseEnv();
    const made = spawner.windows
      ? await nodeEval(spawner, env, 'const{tmpdir}=require("os");console.log(require("fs").mkdtempSync(require("path").join(tmpdir(),"zotero-chat-catalog-")))')
      : await spawner.run("/bin/sh", ["-c", 'mktemp -d "${TMPDIR:-/tmp}/zotero-chat-catalog.XXXXXX"'], { env, timeoutMs: 10_000 });
    const cwd = made.stdout.trim();
    if (made.code !== 0 || !cwd) throw new Error("could not create a temporary workspace to read the agent's options");
    try {
      const session = await runtime.start({ backend: id, cwd, brief: "", ephemeral: true });
      try {
        return {
          models: session.models(),
          modes: session.modes(),
          efforts: session.efforts(),
          ...(session.currentModel() ? { model: session.currentModel()! } : {}),
          ...(session.currentMode() ? { mode: session.currentMode()! } : {}),
          ...(session.currentEffort() ? { effort: session.currentEffort()! } : {}),
        };
      } finally {
        await session.close();
      }
    } finally {
      await (spawner.windows
        ? nodeEval(spawner, env, 'require("fs").rmSync(process.argv[1],{recursive:true,force:true})', cwd)
        : spawner.run("/bin/sh", ["-c", CATALOG_CLEANUP, "sh", cwd], { env, timeoutMs: 10_000 })
      ).catch(() => undefined);
    }
  }

  let detecting: Promise<BackendStatus[]> | null = null;

  async function detectAll(): Promise<BackendStatus[]> {
    const env = await spawner.baseEnv();
    const node = await resolveNode(env);
    const nodeEnv = node ? withPathFirst(env, dirnameOf(node)) : env;
    const npm = node ? await findBinary(spawner, nodeEnv, "npm") : null;
    const statuses = await Promise.all(
      BACKEND_IDS.map(async (id): Promise<BackendStatus> => {
        const spec = BACKENDS[id];
        const base = { id, label: spec.label };
        if (isNative(spec)) {
          // Nothing to install, and no login that says more than "can chat" (probeLogin): found is ready.
          return (await findCli(spawner, env, spec)) ? { ...base, available: true } : { ...base, available: false, reason: t(spec.cli.hint) };
        }
        if (!node) return { ...base, available: false, reason: nodeMissing() };
        const cli = await findCli(spawner, env, spec);
        if (spec.cli && !cli) return { ...base, available: false, reason: t(spec.cli.hint) };
        const installed = await locateBridge(spawner, nodeEnv, node, bridgeDir, spec).catch(() => null);
        if (!installed && !npm) return { ...base, available: false, reason: t("agent.npmMissing", { agent: spec.label }) };
        if (id === "claude-code" && opts.claudeProfile) {
          try {
            const profile = await opts.claudeProfile();
            if (profile) return { ...base, available: true, profileModel: profile.model };
          } catch { return { ...base, available: false, reason: t("settings.claudeProfileError") }; }
        }
        // The Codex chats run is the one asked. That is the user's own when it is at least as new as the bridge's
        // (systemCodexForChats), else the bundled one, which can be older than the one on PATH: then a config.toml
        // only the newer one reads is reported here, not as "failed to load workspace requirements" at the first
        // message (#811). The Codex on PATH answers before the bridge is installed, or when the OS killed the
        // bundled one; either Codex can be killed while the other works (#797), so a probe that could not tell
        // never hides a successful one.
        const found = id === "codex" && installed ? await locateBundledCodex(spawner, nodeEnv, node, installed) : null;
        const own = found ? await systemCodexForChats(spawner, nodeEnv, node, cli, found) : null;
        const bundled = found && !own ? found.entry : null;
        let login = bundled ? await probeLogin(spawner, nodeEnv, id, node, [bundled]) : {};
        if (cli && (!bundled || (login.loggedIn !== true && !login.configError && (login.reason || login.loggedIn === undefined)))) {
          const system = await probeLogin(spawner, own ? nodeEnv : env, id, own ?? cli);
          if (!bundled || system.loggedIn === true || !login.reason) login = system;
        }
        if (login.loggedIn === false) return { ...base, available: false, reason: login.reason ?? `${t("agent.notSignedIn", { agent: spec.label })} ${spec.cli ? t(spec.cli.hint) : ""}`.trim() };
        return { ...base, available: true, ...(login.account ? { account: login.account } : {}) };
      }),
    );
    if (opts.customAgent) {
      try {
        const config = readCustomAgent(opts.customAgent());
        await customCommand(config, { ...env, ...config.env }, true);
        statuses.push({ id: "custom", label: config.label || t("agent.custom.label"), available: true });
      } catch (e) {
        statuses.push({ id: "custom", label: t("agent.custom.label"), available: false, reason: e instanceof Error ? e.message : String(e) });
      }
    }
    return statuses;
  }

  const runtime: AgentRuntime = {
    catalog(id: BackendId): Promise<Catalog> {
      if (id === "custom" || (id === "claude-code" && opts.claudeProfile)) return probeCatalog(id);
      let p = catalogs.get(id);
      if (!p) {
        p = probeCatalog(id);
        catalogs.set(id, p);
        // A failure is not remembered: the next call tries again.
        p.catch(() => {
          if (catalogs.get(id) === p) catalogs.delete(id);
        });
      }
      return p;
    },

    detect(): Promise<BackendStatus[]> {
      // One at a time: the setup check and the agent list ask together, and each run starts a dozen or more processes
      // (among them every agent's own CLI, for its sign-in).
      return (detecting ??= detectAll().finally(() => { detecting = null; }));
    },

    async start(start: StartOpts): Promise<AgentSession> {
      if (start.backend === "custom") {
        if (start.locked) throw new Error(t("agent.custom.noTranslate"));
        const config = readCustomAgent(opts.customAgent?.());
        const base = await spawner.baseEnv();
        const env = bridgeEnv({ ...base, ...config.env }, { extra: start.env });
        const withPath = (start.path ?? []).reduceRight((e, dir) => withPathFirst(e, dir), env);
        const client = await AcpClient.spawn({ spawner, command: await customCommand(config, withPath), args: config.args,
          cwd: start.cwd, env: withPath, ...(opts.initTimeoutMs !== undefined ? { initTimeoutMs: opts.initTimeoutMs } : {}) });
        return AcpAgentSession.open(client, backendOf("custom"), start);
      }
      const spec = BACKENDS[start.backend];
      const login = await spawner.baseEnv();
      const keyed = start.auth === "subscription" ? stripApiKeys(login, spec.apiKeyVars) : login;
      const env = (start.path ?? []).reduceRight((e, dir) => withPathFirst(e, dir), keyed);
      const timeout = opts.initTimeoutMs !== undefined ? { initTimeoutMs: opts.initTimeoutMs } : {};
      if (isNative(spec)) {
        const cli = await findCli(spawner, env, spec);
        if (!cli) throw new Error(t(spec.cli.hint));
        if (spec.id === "antigravity") {
          // No verified tools-off mode in agy acp. Never run the isolated selection translator with unrestricted tools.
          if (start.locked) throw new Error(t("agent.agt.translate"));
          // agy uses its own login. Filter even per-launch overrides, including mixed-case Windows keys.
          const childEnv = bridgeEnv(env, { extra: start.env });
          for (const key of Object.keys(childEnv)) if (spec.apiKeyVars.includes(key.toUpperCase())) delete childEnv[key];
          const client = await AcpClient.spawn({ spawner, command: cli, args: spec.acpArgs, cwd: start.cwd, env: childEnv, ...timeout });
          try {
            return await AcpAgentSession.open(client, spec, start);
          } catch (e) {
            if (e instanceof Error && /authentication required|not logged in|not authenticated|-32000/i.test(e.message)) throw new Error(t("agent.agt.login"));
            throw e;
          }
        }
        const extra = { ...start.env, ...(start.locked ? await lockedEnv(spawner, env, spec, start) : {}) };
        const client = await AcpClient.spawn({ spawner, command: cli, args: spec.acpArgs, cwd: start.cwd, env: bridgeEnv(env, { extra }), ...timeout });
        return AcpAgentSession.open(client, spec, start);
      }
      const node = await resolveNode(env);
      if (!node) throw new Error(nodeMissing());
      const [bridge, claude] = await Promise.all([
        ensureBridge({ spawner, env, node, bridgeDir, spec, ...(opts.onProgress ? { onProgress: opts.onProgress } : {}) }),
        spec.claudeMeta ? findClaudeExecutable(spawner, withPathFirst(env, dirnameOf(node)), node) : null,
      ]);
      const extra: Record<string, string> = { ...start.env, ...(start.locked ? await lockedEnv(spawner, env, spec, start) : {}) };
      if (start.backend === "codex" && !(extra.CODEX_PATH ?? env.CODEX_PATH)) {
        // Chats run the user's own Codex when it is at least as new as the bridge's (#811); see systemCodexForChats.
        const nodeEnv = withPathFirst(env, dirnameOf(node));
        const found = await locateBundledCodex(spawner, nodeEnv, node, bridge);
        const own = found ? await systemCodexForChats(spawner, nodeEnv, node, await findCli(spawner, env, spec), found) : null;
        if (own) extra.CODEX_PATH = own;
      }
      const childEnv = bridgeEnv(env, { claudeExecutable: claude, node, extra });
      const profile = start.backend === "claude-code" ? await opts.claudeProfile?.() : undefined;
      if (profile) {
        applyClaudeProfile(childEnv, profile);
        start = { ...start, model: profile.model, claudeProfile: true };
      }
      const client = await AcpClient.spawn({
        spawner,
        command: node,
        args: [bridge.entry],
        cwd: start.cwd,
        env: childEnv,
        ...timeout,
      });
      return AcpAgentSession.open(client, spec, start);
    },
  };
  return runtime;
}
