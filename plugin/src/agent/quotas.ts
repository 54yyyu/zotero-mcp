import type { CodexQuota, Proc } from "../types.ts";
import { JsonRpcPeer } from "./jsonrpc.ts";

interface CodexWindow {
  usedPercent?: unknown;
  windowDurationMins?: unknown;
}

export async function readCodexQuota(proc: Proc): Promise<CodexQuota> {
  const peer = new JsonRpcPeer(proc);
  const timeout = setTimeout(() => peer.close("Codex usage request timed out"), 15_000);
  try {
    await peer.request("initialize", {
      clientInfo: { name: "zotero-chat", title: "Zotero Chat", version: "1" },
      capabilities: { experimentalApi: true },
    });
    peer.notify("initialized");
    const { rateLimits } = await peer.request<{ rateLimits?: { primary?: CodexWindow; secondary?: CodexWindow } }>("account/rateLimits/read", {});
    const windows = [rateLimits?.primary, rateLimits?.secondary];
    function remaining(minutes: number): number {
      const used = windows.find(bucket => bucket?.windowDurationMins === minutes)?.usedPercent;
      if (typeof used !== "number" || !Number.isFinite(used)) throw new Error("Codex did not report both quota windows");
      return Math.max(0, Math.min(100, 100 - Math.round(used)));
    }
    return { fiveHour: remaining(300), weekly: remaining(10080) };
  } finally {
    clearTimeout(timeout);
    peer.close("usage read finished");
    await proc.kill().catch(() => undefined);
  }
}
