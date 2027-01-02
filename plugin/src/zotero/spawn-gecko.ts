// Spawner for Gecko: Subprocess.sys.mjs underneath. agent/ is handed this instead of node:child_process.
import type { Proc, Spawner } from "../types.ts";
import { cmdLine, shimTarget, windowsEnvFrom, windowsPathSearch, windowsSearchEnv } from "../agent/windows.ts";

const FALLBACK_PATH = ["/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"];

function Subprocess(): any {
  return ChromeUtils.importESModule("resource://gre/modules/Subprocess.sys.mjs").Subprocess;
}

const isWindows = () => Services.appinfo.OS === "WINNT";
const system32 = (exe: string) => `${Services.env.get("SystemRoot") || "C:\\Windows"}\\System32\\${exe}`;

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** Output of a short helper command; never throws. */
async function quick(command: string, args: string[]): Promise<string> {
  try {
    const p = await Subprocess().call({ command, arguments: args, environmentAppend: true, stderr: "pipe" });
    let out = "", c: string;
    while ((c = await p.stdout.readString())) out += c;
    await p.wait();
    return out;
  } catch {
    return "";
  }
}

/** pid plus every descendant, children first: a bridge's grandchildren must not outlive it. */
async function tree(pid: number): Promise<number[]> {
  const kids = (await quick("/usr/bin/pgrep", ["-P", String(pid)])).split("\n").map(Number).filter(Boolean);
  const below = await Promise.all(kids.map(tree));
  return [...below.flat(), pid];
}

function parseEnv(text: string): Record<string, string> {
  const env: Record<string, string> = {};
  for (const line of text.split(/\r?\n/)) {
    const m = /^([A-Za-z_][A-Za-z0-9_()]*)=(.*)$/.exec(line); // Windows has ProgramFiles(x86)
    if (m) env[m[1]!] = m[2]!;
  }
  return env;
}

class GeckoProc implements Proc {
  readonly pid: number;
  readonly exited: Promise<number | null>;
  /** Both pipes read to their end: everything the process wrote has been handed on. */
  readonly drained: Promise<unknown>;
  private chain: Promise<unknown> = Promise.resolve();
  private lineCb: ((l: string) => void) | null = null;
  private errCb: ((c: string) => void) | null = null;
  private lines: string[] = [];
  private errs: string[] = [];
  private gone = false;

  private p: any;

  constructor(p: any) {
    this.p = p;
    this.pid = p.pid;
    this.exited = p.wait().then((r: any) => { this.gone = true; return typeof r.exitCode === "number" && r.exitCode >= 0 ? r.exitCode : null; });
    this.drained = Promise.all([
      this.pump(p.stdout, (line) => (this.lineCb ? this.lineCb(line) : this.lines.push(line)), true),
      this.pump(p.stderr, (chunk) => (this.errCb ? this.errCb(chunk) : this.errs.push(chunk)), false),
    ]);
  }

  private async pump(stream: any, emit: (s: string) => void, byLine: boolean) {
    let buf = "", chunk: string;
    try {
      while ((chunk = await stream.readString())) {
        if (!byLine) { emit(chunk); continue; }
        buf += chunk;
        let i: number;
        while ((i = buf.indexOf("\n")) >= 0) { emit(buf.slice(0, i)); buf = buf.slice(i + 1); }
      }
    } catch { /* the pipe closed under us */ }
    if (byLine && buf) emit(buf);
  }

  write(data: string): void {
    this.chain = this.chain.then(() => this.p.stdin.write(data)).catch(() => {});
  }

  endInput(): void {
    this.chain = this.chain.then(() => this.p.stdin.close()).catch(() => {});
  }

  onStdoutLine(cb: (line: string) => void): void {
    this.lineCb = cb;
    for (const l of this.lines.splice(0)) cb(l);
  }

  onStderr(cb: (chunk: string) => void): void {
    this.errCb = cb;
    for (const c of this.errs.splice(0)) cb(c);
  }

  async kill(): Promise<void> {
    if (this.gone) return;
    if (isWindows()) {
      await quick(system32("taskkill.exe"), ["/PID", String(this.pid), "/T", "/F"]);
      await Promise.race([this.exited, sleep(2000)]);
      return;
    }
    const pids = await tree(this.pid);
    await quick("/bin/kill", ["-TERM", ...pids.map(String)]);
    for (let i = 0; i < 20 && !this.gone; i++) await sleep(150);
    if (!this.gone) await quick("/bin/kill", ["-KILL", ...pids.map(String)]);
    await Promise.race([this.exited, sleep(2000)]);
  }
}

let baseEnvCache: Promise<Record<string, string>> | null = null;

/** Windows has no login shell: enumerate variable names via `set`, then read lossless Unicode values from Services.env (#921). */
async function loadWindowsEnv(): Promise<Record<string, string>> {
  const raw = await quick(Services.env.get("ComSpec") || system32("cmd.exe"), ["/d", "/c", "set"]);
  return windowsEnvFrom(raw, Services.env);
}

async function loadBaseEnv(): Promise<Record<string, string>> {
  if (isWindows()) return loadWindowsEnv();
  const process = parseEnv(await quick("/usr/bin/env", []));
  const shell = Services.env.get("SHELL") || "/bin/zsh";
  // -i as well as -l: nvm and friends are usually set up in .zshrc, which a login shell alone skips.
  let login: Record<string, string> = {};
  try {
    const p = await Subprocess().call({
      command: shell,
      arguments: ["-lic", 'printf "\\n__ZMC_ENV__\\n"; /usr/bin/env'],
      environmentAppend: true,
      stderr: "pipe",
    });
    let out = "", c: string;
    const read = (async () => { while ((c = await p.stdout.readString())) out += c; })();
    const done = await Promise.race([read.then(() => true), sleep(10000).then(() => false)]);
    if (!done) await p.kill(0);
    const i = out.lastIndexOf("__ZMC_ENV__");
    if (i >= 0) login = parseEnv(out.slice(i + "__ZMC_ENV__".length));
  } catch { /* fall through to the process env */ }
  const home = process.HOME || "";
  const merged = { ...process, ...login };
  if (!login.PATH) merged.PATH = [process.PATH, ...FALLBACK_PATH.map((d) => d.replace("~", home))].filter(Boolean).join(":");
  return merged;
}

/** A `.cmd`: the program an npm shim wraps (see agent/windows.ts), else cmd.exe. */
async function windowsShim(sp: any, shim: string, args: string[], env: Record<string, string>): Promise<[string, string[]]> {
  try {
    const target = shimTarget(await IOUtils.readUTF8(shim));
    if (target) {
      const file = PathUtils.join(PathUtils.parent(shim)!, ...target.split("\\"));
      return /\.exe$/i.test(file) ? [file, args] : [await sp.pathSearch("node.exe", windowsSearchEnv(env)), [file, ...args]];
    }
  } catch { /* not readable, or no node on PATH: cmd.exe below */ }
  return cmdLine(Services.env.get("ComSpec") || system32("cmd.exe"), shim, args);
}

export function createGeckoSpawner(): Spawner {
  async function launch(command: string, args: string[], opts: { cwd?: string; env: Record<string, string> }) {
    const sp = Subprocess();
    let exe = /[\\/]/.test(command) ? command : await sp.pathSearch(command, isWindows() ? windowsSearchEnv(opts.env) : opts.env);
    if (isWindows() && /\.(cmd|bat)$/i.test(exe)) [exe, args] = await windowsShim(sp, exe, args, opts.env);
    return sp.call({ command: exe, arguments: args, environment: opts.env, environmentAppend: false, workdir: opts.cwd, stderr: "pipe" });
  }
  return {
    windows: isWindows(),
    async spawn(command, args, opts) {
      return new GeckoProc(await launch(command, args, opts));
    },
    async run(command, args, opts) {
      const proc = new GeckoProc(await launch(command, args, opts));
      let stdout = "", stderr = "";
      proc.onStdoutLine((l) => { stdout += l + "\n"; });
      proc.onStderr((c) => { stderr += c; });
      const timer = opts.timeoutMs ? setTimeout(() => { void proc.kill(); }, opts.timeoutMs) : null;
      const code = await proc.exited;
      if (timer) clearTimeout(timer);
      // The exit can be seen before the last output is read. Wait for the pipes' end, not for a guessed delay (30 ms
      // of sleep on each of the ten or so helpers ahead of a session, and still no guarantee); the cap is for a
      // grandchild that keeps a pipe open after the command is gone.
      await Promise.race([proc.drained, sleep(250)]);
      return { code, stdout, stderr };
    },
    baseEnv() {
      return (baseEnvCache ??= loadBaseEnv());
    },
    ...(isWindows()
      ? {
          pathSearch(name: string, env: Record<string, string>) {
            const sp = Subprocess();
            return windowsPathSearch((candidate, searchEnv) => sp.pathSearch(candidate, searchEnv), name, env);
          },
        }
      : {}),
  };
}
