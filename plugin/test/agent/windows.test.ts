// Windows: no /bin/sh anywhere on the detection and launch path (#700). A scripted Spawner plays where.exe and node.
import assert from "node:assert/strict";
import { copyFileSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { after, describe, it } from "node:test";
import { BACKENDS } from "../../src/agent/backends.ts";
import { dirnameOf, findBinary, withPathFirst } from "../../src/agent/env.ts";
import { createRuntime, prepareWorkspace } from "../../src/agent/index.ts";
import { cmdLine, shimTarget } from "../../src/agent/windows.ts";
import type { Spawner } from "../../src/types.ts";
import { createNodeSpawner } from "../node-spawner.ts";
import { cleanupTemp, fakeBridgeDir, tempDir } from "./helpers.ts";

after(cleanupTemp);

const ENV = { PATH: "C:\\Windows\\System32;C:\\Program Files\\nodejs", HOME: "C:\\Users\\me", SystemRoot: "C:\\Windows" };
const NODE = "C:\\Program Files\\nodejs\\node.exe";
const NPM_DIR = "C:\\Users\\me\\AppData\\Roaming\\npm";
const WHERE = "C:\\Windows\\System32\\where.exe";

/** What where.exe prints for each name, given the PATH it is run with (extension-less npm shim first, as npm leaves it). */
const FOUND: Record<string, string[]> = {
  node: [NODE],
  npm: ["C:\\Program Files\\nodejs\\npm", "C:\\Program Files\\nodejs\\npm.cmd"],
  codex: [`${NPM_DIR}\\codex`, `${NPM_DIR}\\codex.cmd`, `${NPM_DIR}\\codex.ps1`],
};

function windows(extra: (command: string, args: string[]) => { code: number; stdout: string } | undefined = () => undefined) {
  const calls: { command: string; args: string[]; env: Record<string, string> }[] = [];
  const spawner: Spawner = {
    windows: true,
    baseEnv: async () => ENV,
    spawn: async () => {
      throw new Error("not used");
    },
    run: async (command, args, o) => {
      calls.push({ command, args, env: o.env });
      if (command === "/bin/sh") throw new Error("File at path \"/bin/sh\" does not exist, or is not executable.");
      const mine = extra(command, args);
      if (mine) return { ...mine, stderr: "" };
      if (command === WHERE) {
        const hits = FOUND[args[0]!] ?? [];
        return { code: hits.length ? 0 : 1, stdout: hits.map((h) => h + "\r\n").join(""), stderr: "" };
      }
      return { code: 0, stdout: "", stderr: "" };
    },
  };
  return { spawner, calls };
}

describe("windows: finding binaries", () => {
  it("findBinary asks where.exe and takes the first real executable, not npm's extension-less shim", async () => {
    const { spawner, calls } = windows();
    assert.equal(await findBinary(spawner, ENV, "codex"), `${NPM_DIR}\\codex.cmd`);
    assert.equal(await findBinary(spawner, ENV, "node"), NODE);
    assert.equal(calls[0]!.command, WHERE);
    assert.deepEqual(calls[0]!.args, ["codex"]);
  });

  it("extra directories are searched too, with backslashes; a miss is null", async () => {
    const { spawner, calls } = windows();
    assert.equal(await findBinary(spawner, ENV, "claude", ["C:\\Users\\me/.local/bin"]), null);
    assert.equal(calls[0]!.env["PATH"], `${ENV.PATH};C:\\Users\\me\\.local\\bin`);
  });

  it("a Spawner that cannot start where.exe gives null, not a throw", async () => {
    const { spawner } = windows();
    spawner.run = async () => {
      throw new Error("nope");
    };
    assert.equal(await findBinary(spawner, ENV, "node"), null);
  });

  it("Windows paths: dirnameOf and PATH ordering", () => {
    assert.equal(dirnameOf(NODE), "C:\\Program Files\\nodejs");
    assert.equal(dirnameOf("/usr/bin/node"), "/usr/bin");
    assert.equal(withPathFirst({ PATH: "C:\\a;C:\\b" }, "C:\\b")["PATH"], "C:\\b;C:\\a");
    assert.equal(withPathFirst({ PATH: "/a:/b" }, "/c")["PATH"], "/c:/a:/b");
  });

  it("zotero-cli found outside PATH (uv's %USERPROFILE%\\.local\\bin): its folder is what goes first on the agent's PATH", () => {
    // host.ts cut the path at its last "/": a Windows path has none, so the "folder" was the file's path less a letter.
    const cli = "C:\\Users\\you\\.local\\bin\\zotero-cli.exe";
    assert.equal(withPathFirst({ PATH: "C:\\Windows" }, dirnameOf(cli))["PATH"], "C:\\Users\\you\\.local\\bin;C:\\Windows");
  });
});

describe("windows: npm .cmd shims", () => {
  const CODEX = [
    "@ECHO off",
    "GOTO start",
    ":find_dp0",
    "SET dp0=%~dp0",
    "EXIT /b",
    ":start",
    "SETLOCAL",
    "CALL :find_dp0",
    'IF EXIST "%dp0%\\node.exe" (',
    '  SET "_prog=%dp0%\\node.exe"',
    ") ELSE (",
    '  SET "_prog=node"',
    "  SET PATHEXT=%PATHEXT:;.JS;=;%",
    ")",
    'endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*',
  ].join("\r\n");

  it("shimTarget finds the script behind the shim, and skips the node.exe the shim probes", () => {
    assert.equal(shimTarget(CODEX), "node_modules\\@openai\\codex\\bin\\codex.js");
    assert.equal(shimTarget('@"%dp0%\\node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe"   %*'), "node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe");
    assert.equal(shimTarget("@echo off\r\nsome-other-tool %*"), null);
  });

  // Node's own C:\Program Files\nodejs\npm.cmd is not a cmd-shim: it runs npm-cli.js through %NODE_EXE%.
  const NPM = [
    "@ECHO OFF",
    "SETLOCAL",
    'SET "NODE_EXE=%~dp0\\node.exe"',
    'IF NOT EXIST "%NODE_EXE%" (',
    '  SET "NODE_EXE=node"',
    ")",
    'SET "NPM_PREFIX_JS=%~dp0\\node_modules\\npm\\bin\\npm-prefix.js"',
    'SET "NPM_CLI_JS=%~dp0\\node_modules\\npm\\bin\\npm-cli.js"',
    'FOR /F "delims=" %%F IN (\'CALL "%NODE_EXE%" "%NPM_PREFIX_JS%"\') DO (',
    '  SET "NPM_PREFIX_NPM_CLI_JS=%%F\\node_modules\\npm\\bin\\npm-cli.js"',
    ")",
    'IF EXIST "%NPM_PREFIX_NPM_CLI_JS%" (',
    '  SET "NPM_CLI_JS=%NPM_PREFIX_NPM_CLI_JS%"',
    ")",
    "",
    '"%NODE_EXE%" "%NPM_CLI_JS%" %*',
  ].join("\r\n");

  it("shimTarget finds npm-cli.js behind Node's own npm.cmd, so npm is not run through cmd.exe (#730)", () => {
    assert.equal(shimTarget(NPM), "node_modules\\npm\\bin\\npm-cli.js");
    assert.equal(shimTarget(NPM.replaceAll("NPM_CLI_JS", "NPX_CLI_JS").replace("npm-cli.js", "npx-cli.js")), "node_modules\\npm\\bin\\npx-cli.js");
  });

  it("anything else goes through cmd.exe", () => {
    assert.deepEqual(cmdLine("C:\\Windows\\System32\\cmd.exe", "C:\\x\\a.bat", ["b"]), ["C:\\Windows\\System32\\cmd.exe", ["/d", "/c", "C:\\x\\a.bat", "b"]]);
  });
});

it("passes the executable behind claude.cmd to the Windows ACP bridge", { skip: process.platform !== "win32" }, async () => {
  const prefix = tempDir("zmc npm prefix ");
  const target = join(prefix, "node_modules", "@anthropic-ai", "claude-code", "bin");
  mkdirSync(target, { recursive: true });
  const systemRoot = process.env["SystemRoot"] ?? "C:\\Windows";
  const executable = join(target, "claude.exe");
  copyFileSync(join(systemRoot, "System32", "where.exe"), executable);
  writeFileSync(join(prefix, "claude.cmd"), '@"%dp0%\\node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe" %*\r\n');
  const spawner = createNodeSpawner({ baseEnv: { PATH: prefix, SystemRoot: systemRoot, PATHEXT: ".EXE;.CMD" } });
  const runtime = createRuntime({ spawner: { ...spawner, windows: true }, bridgeDir: fakeBridgeDir(["claude-code"]), nodePath: process.execPath });
  const dump = join(prefix, "bridge-env.json");
  const session = await runtime.start({ backend: "claude-code", cwd: prefix, brief: "", env: { MOCK_DUMP: dump } });
  try {
    const { env } = JSON.parse(readFileSync(dump, "utf8")) as { env: Record<string, string> };
    assert.equal(env["CLAUDE_CODE_EXECUTABLE"], executable);
  } finally {
    await session.close();
  }
});

describe("windows: Codex executable for chats", () => {
  const bundledVersion = "0.159.3";
  const newVersion = "0.172.0";
  const shim = '@"%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n';

  function npmCodex({ arch = "x64", layout = "hoisted", missingExe = false } = {}) {
    // The resolver returns real paths; on macOS the temp dir is a /var -> /private/var symlink.
    const prefix = realpathSync(tempDir("zmc Codex npm prefix "));
    const pkg = join(prefix, "node_modules", "@openai", "codex");
    const cli = join(prefix, "codex.cmd");
    mkdirSync(join(pkg, "bin"), { recursive: true });
    writeFileSync(join(pkg, "bin", "codex.js"), 'throw new Error("launcher must not run during resolution");');
    writeFileSync(cli, shim);
    const platformPkg = layout === "vendor" ? pkg : join(layout === "nested" ? pkg : prefix, "node_modules", "@openai", `codex-win32-${arch}`);
    mkdirSync(platformPkg, { recursive: true });
    if (layout !== "vendor") writeFileSync(join(platformPkg, "package.json"), "{}");
    const triple = arch === "arm64" ? "aarch64-pc-windows-msvc" : "x86_64-pc-windows-msvc";
    const exe = join(platformPkg, "vendor", triple, "bin", "codex.exe");
    if (!missingExe) {
      mkdirSync(join(platformPkg, "vendor", triple, "bin"), { recursive: true });
      writeFileSync(exe, ""); // The Spawner simulates the native version probe.
    }
    return { cli, exe };
  }

  async function startCodex({ cli, exe, arch = "x64", version = newVersion, versionExit = 0, baseOverride, chatOverride }: {
    cli: string; exe?: string; arch?: string; version?: string; versionExit?: number; baseOverride?: string; chatOverride?: string;
  }) {
    const bridgeDir = fakeBridgeDir(["codex"]);
    const bundled = join(bridgeDir, "node_modules", "@openai", "codex");
    mkdirSync(bundled, { recursive: true });
    writeFileSync(join(bundled, "package.json"), JSON.stringify({ version: bundledVersion, bin: "codex.js" }));
    writeFileSync(join(bundled, "codex.js"), "");

    const env = { ...ENV, ...(baseOverride ? { CODEX_PATH: baseOverride } : {}) };
    const base = createNodeSpawner({ baseEnv: env });
    const probes: string[] = [];
    let codexPath: string | undefined;
    const spawner: Spawner = {
      ...base,
      windows: true,
      run(command, args, opts) {
        if (command === WHERE) {
          assert.deepEqual(args, ["codex"]);
          return Promise.resolve({ code: 0, stdout: cli + "\r\n", stderr: "" });
        }
        if (args[0] === "--version") {
          assert.deepEqual(args, ["--version"]);
          probes.push(command);
          return Promise.resolve({ code: command === exe ? versionExit : 1, stdout: `codex-cli ${version}\n`, stderr: "" });
        }
        assert.equal(command, process.execPath);
        assert.equal(args[0], "-e");
        // Exercise both Windows platform packages using the real Node resolution script and filesystem.
        return base.run(command, ["-e", `Object.defineProperty(process, "arch", {value: ${JSON.stringify(arch)}});\n${args[1]}`, ...args.slice(2)], opts);
      },
      spawn(command, args, opts) {
        codexPath = opts.env.CODEX_PATH;
        return base.spawn(command, args, opts);
      },
    };
    const session = await createRuntime({ spawner, bridgeDir, nodePath: process.execPath }).start({
      backend: "codex", cwd: bridgeDir, brief: "", ...(chatOverride ? { env: { CODEX_PATH: chatOverride } } : {}),
    });
    await session.close();
    return { codexPath, probes };
  }

  for (const { arch, layout } of [{ arch: "x64", layout: "hoisted" }, { arch: "arm64", layout: "nested" }, { arch: "x64", layout: "vendor" }]) {
    it(`passes codex.exe from the ${arch} ${layout} npm layout with spaces to the bridge`, async () => {
      const { cli, exe } = npmCodex({ arch, layout });
      assert.deepEqual(await startCodex({ cli, exe, arch }), { codexPath: exe, probes: [exe] });
    });
  }

  it("passes codex.exe found directly on PATH at the same version as bundled", async () => {
    const exe = join(tempDir(), "codex.exe");
    assert.deepEqual(await startCodex({ cli: exe, exe, version: bundledVersion }), { codexPath: exe, probes: [exe] });
  });

  it("keeps an explicit CODEX_PATH from the environment or chat options", async () => {
    const { cli, exe } = npmCodex();
    const baseOverride = "C:\\my Codex\\codex.exe";
    const chatOverride = "C:\\other Codex\\codex.exe";
    assert.deepEqual(await startCodex({ cli, exe, baseOverride }), { codexPath: baseOverride, probes: [] });
    assert.deepEqual(await startCodex({ cli, exe, baseOverride, chatOverride }), { codexPath: chatOverride, probes: [] });
  });

  it("keeps the bundled Codex if the shim target is unrecognized", async () => {
    const { cli, exe } = npmCodex();
    writeFileSync(cli, '@"%dp0%\\node_modules\\another-cli\\bin\\codex.js" %*\r\n');
    assert.deepEqual(await startCodex({ cli, exe }), { codexPath: undefined, probes: [] });
  });

  it("keeps the bundled Codex if the platform executable is missing", async () => {
    const { cli, exe } = npmCodex({ missingExe: true });
    assert.deepEqual(await startCodex({ cli, exe }), { codexPath: undefined, probes: [] });
  });

  it("keeps the bundled Codex if the native version probe fails or reports an older version", async () => {
    const { cli, exe } = npmCodex();
    assert.deepEqual(await startCodex({ cli, exe, versionExit: 1 }), { codexPath: undefined, probes: [exe] });
    assert.deepEqual(await startCodex({ cli, exe, version: "0.150.1" }), { codexPath: undefined, probes: [exe] });
  });
});

describe("windows: detect and workspace never touch /bin/sh", () => {
  it("detect() finds a .cmd CLI, probes its login through it, and explains the CLIs that are missing", async () => {
    const entry = JSON.stringify({ version: BACKENDS["codex"].version, entry: "C:\\data\\bridges\\node_modules\\p\\index.js" });
    const { spawner, calls } = windows((command, args) => {
      if (command === `${NPM_DIR}\\codex.cmd`) return { code: 0, stdout: "Logged in using ChatGPT\n" };
      if (args[0] === "-e") return { code: 0, stdout: entry + "\n" };
      return undefined;
    });
    const st = Object.fromEntries((await createRuntime({ spawner, bridgeDir: "C:\\data\\bridges" }).detect()).map((s) => [s.id, s]));
    assert.equal(st["codex"]!.available, true, st["codex"]!.reason ?? "");
    assert.equal(st["codex"]!.account, "ChatGPT");
    assert.match(st["claude-code"]!.reason!, /Install Claude Code/);
    assert.ok(calls.some((c) => c.command === `${NPM_DIR}\\codex.cmd` && c.args.join(" ") === "login status"));
    assert.ok(calls.every((c) => c.command !== "/bin/sh"));
  });

  it("prepareWorkspace makes the folder with node, not mkdir -p", async () => {
    const { spawner, calls } = windows();
    assert.equal(await prepareWorkspace(spawner, "C:\\data\\ws"), "C:\\data\\ws");
    const mk = calls.find((c) => c.command === NODE)!;
    assert.deepEqual(mk.args.slice(0, 1), ["-e"]);
    assert.ok(mk.args[1]!.includes("mkdirSync"));
    assert.equal(mk.args[2], "C:\\data\\ws");
    assert.ok(calls.every((c) => c.command !== "/bin/sh"));
  });
});
