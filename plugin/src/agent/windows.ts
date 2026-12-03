// Windows: npm installs a CLI as a `.cmd` shim, and Subprocess (CreateProcess) cannot run a batch file without cmd.exe.
// cmd.exe's own quoting would corrupt an argument with a space or a quote, so the shim is read and the program it
// wraps is run directly (the same `node script.js` or `tool.exe` the shim itself ends in).
import type { Spawner } from "../types.ts";

/**
 * The program an npm `.cmd` shim runs, relative to the shim's folder (`node_modules\@openai\codex\bin\codex.js`), or null
 * when it does not look like one. The shim names it as `"%dp0%\<path>" %*`; the `node.exe` it probes beside itself is skipped.
 * Node's own `npm.cmd`/`npx.cmd` are not shims: they set `NPM_CLI_JS=%~dp0\<path>` and end in `"%NODE_EXE%" "%NPM_CLI_JS%" %*`.
 */
export function shimTarget(shim: string): string | null {
  for (const m of shim.matchAll(/"%dp0%\\([^"%]+)"/g)) if (!/^node(\.exe)?$/i.test(m[1]!)) return m[1]!;
  const cli = /^"%NODE_EXE%"\s+"%(\w+)%"\s+%\*/m.exec(shim)?.[1];
  return cli ? new RegExp(`SET "${cli}=%~dp0\\\\([^"%]+)"`, "i").exec(shim)?.[1] ?? null : null;
}

export async function readShimTarget(spawner: Spawner, env: Record<string, string>, node: string, shim: string): Promise<string | null> {
  const r = await spawner.run(node, ["-e", 'process.stdout.write(require("fs").readFileSync(process.argv[1], "utf8"))', shim], { env, timeoutMs: 10_000 });
  return r.code === 0 ? shimTarget(r.stdout) : null;
}

// Match openai/codex's codex-cli/bin/codex.js: resolve the optional platform package from the launcher,
// falling back to the main package's vendor directory if that platform package cannot be resolved.
const LOCATE_CODEX_EXE = String.raw`
const fs = require("fs"), path = require("path"), { createRequire } = require("module");
const [shim, target] = process.argv.slice(1);
const cpu = { x64: "x86_64", arm64: "aarch64" }[process.arch];
if (!cpu) process.exit(1);
const launcher = fs.realpathSync(path.join(path.dirname(shim), ...target.split("\\")));
let root = path.dirname(path.dirname(launcher));
try {
  root = path.dirname(createRequire(launcher).resolve("@openai/codex-win32-" + process.arch + "/package.json"));
} catch {}
const exe = path.join(root, "vendor", cpu + "-pc-windows-msvc", "bin", "codex.exe");
if (fs.statSync(exe, { throwIfNoEntry: false })?.isFile()) console.log(exe);
`;

/** Resolve a Windows Codex PATH entry to a native executable that codex-acp can launch directly. */
export async function resolveWindowsCodex(spawner: Spawner, env: Record<string, string>, node: string, cli: string): Promise<string | null> {
  if (/\.exe$/i.test(cli)) return cli;
  if (!/\.(cmd|bat)$/i.test(cli)) return null;
  const target = await readShimTarget(spawner, env, node, cli);
  if (!target || !/(?:^|\\)@openai\\codex\\bin\\codex\.js$/i.test(target)) return null;
  const r = await spawner.run(node, ["-e", LOCATE_CODEX_EXE, cli, target], { env, timeoutMs: 10_000 });
  return r.code === 0 ? r.stdout.trim() || null : null;
}

/** The command line for a `.cmd`/`.bat` that is not an npm shim: through cmd.exe, which is only safe while no argument has a space or a quote. */
export const cmdLine = (comspec: string, file: string, args: string[]): [string, string[]] => [comspec, ["/d", "/c", file, ...args]];

/** Executable extensions Windows runs from a PATH search (skips extensionless npm shims). */
export const WINDOWS_EXECUTABLE = /\.(exe|cmd|bat|com)$/i;
const DEFAULT_WINDOWS_EXTS = [".exe", ".cmd", ".bat", ".com"] as const;
const CORE_WINDOWS_ENV_KEYS = ["PATH", "Path", "PATHEXT", "USERPROFILE", "HOME", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "SystemRoot", "ComSpec"] as const;

export interface EnvReader {
  exists?(key: string): boolean;
  get(key: string): string;
}

/**
 * Build a Windows environment dictionary using `cmd.exe /d /c set` only to discover variable names,
 * then reading lossless Unicode values through `reader` (Gecko's `Services.env`), avoiding OEM-codepage
 * corruption of non-ASCII profile paths (#921). Normalizes `Path` to `PATH` and falls back `HOME` to `USERPROFILE`.
 */
export function windowsEnvFrom(rawSetOutput: string, reader: EnvReader): Record<string, string> {
  const env: Record<string, string> = {};
  const keys = new Set<string>(CORE_WINDOWS_ENV_KEYS);
  for (const line of rawSetOutput.split(/\r?\n/)) {
    const m = /^([A-Za-z_][A-Za-z0-9_()]*)=(.*)$/.exec(line);
    if (m) {
      env[m[1]!] = m[2]!;
      keys.add(m[1]!);
    }
  }
  for (const key of keys) {
    try {
      const present = reader.exists ? reader.exists(key) : reader.get(key) !== "";
      if (present) env[key] = reader.get(key);
    } catch { /* keep fallback from set output if reader fails */ }
  }
  const pathKeys = Object.keys(env).filter((k) => k.toUpperCase() === "PATH");
  if (pathKeys.length > 0) {
    const value = env.PATH ?? env[pathKeys[0]!]!;
    for (const k of pathKeys) if (k !== "PATH") delete env[k];
    env.PATH = value;
  }
  if (!env.HOME && env.USERPROFILE) env.HOME = env.USERPROFILE;
  return env;
}

/**
 * Resolve `name` via a Unicode-safe native path search (Gecko's `Subprocess.pathSearch`),
 * probing `.exe`/`.cmd`/`.bat`/`.com` so extensionless npm shims are skipped (#921).
 */
export async function windowsPathSearch(
  search: (candidate: string, env: Record<string, string>) => Promise<string>,
  name: string,
  env: Record<string, string>,
): Promise<string | null> {
  const candidates: string[] = [];
  if (WINDOWS_EXECUTABLE.test(name)) {
    candidates.push(name);
  } else {
    const pathext = (env["PATHEXT"] ?? "")
      .split(";")
      .map((ext) => ext.trim().toLowerCase())
      .filter((ext) => WINDOWS_EXECUTABLE.test(`x${ext}`));
    const exts = pathext.length > 0 ? [...new Set([...pathext, ...DEFAULT_WINDOWS_EXTS])] : [...DEFAULT_WINDOWS_EXTS];
    for (const ext of exts) candidates.push(`${name}${ext}`);
  }
  for (const candidate of candidates) {
    try {
      const found = await search(candidate, env);
      if (found && WINDOWS_EXECUTABLE.test(found)) return found;
    } catch { /* not found under this extension */ }
  }
  return null;
}
