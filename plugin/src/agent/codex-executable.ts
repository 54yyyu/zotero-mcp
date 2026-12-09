import type { Spawner } from "../types.ts";
import { readShimTarget } from "./windows.ts";

// Match openai/codex's launcher: resolve the optional platform package from codex.js, falling back to the main
// package's vendor directory if that platform package cannot be resolved. Do not run the launcher to find out.
const LOCATE_NPM_CODEX = String.raw`
const fs = require("fs"), path = require("path"), { createRequire } = require("module");
const [cli, shimTarget] = process.argv.slice(1);
const platform = shimTarget ? "win32" : process.platform;
const cpu = { x64: "x86_64", arm64: "aarch64" }[process.arch];
const suffix = { darwin: "apple-darwin", win32: "pc-windows-msvc" }[platform];
if (!cpu || !suffix) process.exit(1);
const launcher = fs.realpathSync(shimTarget ? path.join(path.dirname(cli), ...shimTarget.split("\\")) : cli);
let root = path.dirname(path.dirname(launcher));
if (!shimTarget && (path.relative(root, launcher) !== path.join("bin", "codex.js") ||
    JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8")).name !== "@openai/codex")) process.exit(1);
try {
  root = path.dirname(createRequire(launcher).resolve("@openai/codex-" + platform + "-" + process.arch + "/package.json"));
} catch {}
const exe = path.join(root, "vendor", cpu + "-" + suffix, "bin", platform === "win32" ? "codex.exe" : "codex");
if (fs.statSync(exe, { throwIfNoEntry: false })?.isFile()) console.log(exe);
`;

async function resolveNpmCodex(spawner: Spawner, env: Record<string, string>, node: string, cli: string, shimTarget?: string): Promise<string | null> {
  const args = ["-e", LOCATE_NPM_CODEX, cli, ...(shimTarget ? [shimTarget] : [])];
  const result = await spawner.run(node, args, { env, timeoutMs: 10_000 });
  return result.code === 0 ? result.stdout.trim() || null : null;
}

/** A Windows PATH entry: use a native executable directly, or find it behind the official npm shim. */
export async function resolveWindowsCodex(spawner: Spawner, env: Record<string, string>, node: string, cli: string): Promise<string | null> {
  if (/\.exe$/i.test(cli)) return cli;
  if (!/\.(cmd|bat)$/i.test(cli)) return null;
  const target = await readShimTarget(spawner, env, node, cli);
  if (!target || !/(?:^|\\)@openai\\codex\\bin\\codex\.js$/i.test(target)) return null;
  return resolveNpmCodex(spawner, env, node, cli, target);
}

/** A macOS npm PATH entry symlinked to codex.js. Other POSIX installations are left alone. */
export function resolveMacOSCodex(spawner: Spawner, env: Record<string, string>, node: string, cli: string): Promise<string | null> {
  return resolveNpmCodex(spawner, env, node, cli);
}
