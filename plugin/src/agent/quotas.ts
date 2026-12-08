import type { CodexQuota, CodexQuotaWindow, Spawner } from "../types.ts";
import { BACKENDS, findCli } from "./backends.ts";
import { locateBridge, locateBundledCodex, selectCodex, type CodexCommand } from "./bridges.ts";
import { dirnameOf, findBinary, stripApiKeys, withPathFirst } from "./env.ts";
import { JsonRpcPeer } from "./jsonrpc.ts";
import { t } from "../i18n.ts";

interface CodexWindow {
  usedPercent?: unknown;
  windowDurationMins?: unknown;
  resetsAt?: unknown;
}

export async function readCodexQuota(spawner: Spawner, opts: { bridgeDir: string; nodePath?: string }): Promise<CodexQuota> {
  const spec = BACKENDS.codex;
  const base = await spawner.baseEnv();
  const selected = await codexCommand(spawner, base, opts);
  const proc = await spawner.spawn(selected.command, [...selected.args, "app-server"], { env: stripApiKeys(base, spec.apiKeyVars) });
  const peer = new JsonRpcPeer(proc);
  try {
    await rpcRequest(peer, "initialize", {
      clientInfo: { name: "zotero-chat", title: "Zotero Chat", version: "1" },
      capabilities: { experimentalApi: true },
    });
    peer.notify("initialized");
    const response = await rpcRequest<{ rateLimits?: { primary?: CodexWindow; secondary?: CodexWindow } }>(peer, "account/rateLimits/read", {});
    const windows = [codexWindow(response.rateLimits?.primary), codexWindow(response.rateLimits?.secondary)];
    if (!windows[0] || !windows[1] || windows[0].window === windows[1].window) throw new Error("Codex did not report both quota windows");
    const byId = new Map(windows.map((window) => [window!.window, window!]));
    return { windows: [byId.get("5h")!, byId.get("weekly")!] };
  } finally {
    peer.close("usage read finished");
    await proc.kill().catch(() => undefined);
  }
}

async function codexCommand(spawner: Spawner, env: Record<string, string>, opts: { bridgeDir: string; nodePath?: string }): Promise<CodexCommand> {
  if (env.CODEX_PATH) return { command: env.CODEX_PATH, args: [], system: true };
  const spec = BACKENDS.codex;
  const cli = await findCli(spawner, env, spec);
  const node = opts.nodePath ?? await findBinary(spawner, env, "node");
  const bridge = node ? await locateBridge(spawner, env, node, opts.bridgeDir, spec).catch(() => null) : null;
  const bundled = node && bridge ? await locateBundledCodex(spawner, withPathFirst(env, dirnameOf(node)), node, bridge) : null;
  if (node && bundled) return selectCodex(spawner, withPathFirst(env, dirnameOf(node)), node, cli, bundled);
  if (cli) return { command: cli, args: [], system: true };
  throw new Error(t(spec.cli!.hint));
}

function codexWindow(bucket: CodexWindow | undefined): CodexQuotaWindow | null {
  if (typeof bucket?.usedPercent !== "number" || !Number.isFinite(bucket.usedPercent)) return null;
  if (bucket.windowDurationMins !== 300 && bucket.windowDurationMins !== 10080) return null;
  const window = bucket.windowDurationMins === 300 ? "5h" : "weekly";
  const remainingPercent = Math.max(0, Math.min(100, 100 - Math.round(bucket.usedPercent)));
  const resetAt = typeof bucket.resetsAt === "number" && Number.isFinite(bucket.resetsAt) && bucket.resetsAt > 0 ? bucket.resetsAt * 1000 : undefined;
  return { window, remainingPercent, ...(resetAt ? { resetAt } : {}) };
}

function rpcRequest<T>(peer: JsonRpcPeer, method: string, params: unknown): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Codex did not answer ${method} within 15000 ms`)), 15_000);
    peer.request<T>(method, params).then(
      (value) => { clearTimeout(timer); resolve(value); },
      (error: unknown) => { clearTimeout(timer); reject(error); },
    );
  });
}
