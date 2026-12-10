// Regression tests for Windows non-ASCII user profile paths (#921).
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { findBinary } from "../../src/agent/env.ts";
import { windowsEnvFrom, windowsPathSearch } from "../../src/agent/windows.ts";
import type { Spawner } from "../../src/types.ts";

describe("windows: non-ASCII user profile env and binary lookup (#921)", () => {
  it("windowsEnvFrom reads lossless Unicode values via Services.env instead of corrupted cmd.exe output", () => {
    const unicodeHome = "C:\\Users\\张三";
    const unicodePath = `${unicodeHome}\\.local\\bin;${unicodeHome}\\AppData\\Roaming\\npm;C:\\Program Files\\nodejs`;
    const nativeEnv: Record<string, string> = {
      Path: unicodePath,
      USERPROFILE: unicodeHome,
      TEMP: `${unicodeHome}\\AppData\\Local\\Temp`,
      SystemRoot: "C:\\Windows",
      PATHEXT: ".COM;.EXE;.BAT;.CMD",
    };
    const corruptedSetOutput = [
      "Path=C:\\Users\\\uFFFD\uFFFD\\.local\\bin;C:\\Users\\\uFFFD\uFFFD\\AppData\\Roaming\\npm",
      "USERPROFILE=C:\\Users\\\uFFFD\uFFFD",
      "TEMP=C:\\Users\\\uFFFD\uFFFD\\AppData\\Local\\Temp",
      "SystemRoot=C:\\Windows",
    ].join("\r\n");

    const env = windowsEnvFrom(corruptedSetOutput, {
      exists: (k) => Object.prototype.hasOwnProperty.call(nativeEnv, k),
      get: (k) => nativeEnv[k] ?? "",
    });

    assert.equal(env.USERPROFILE, unicodeHome);
    assert.equal(env.HOME, unicodeHome);
    assert.equal(env.PATH, unicodePath);
    assert.equal(env.Path, undefined);
    assert.equal(env.TEMP, `${unicodeHome}\\AppData\\Local\\Temp`);
    assert.equal(env.PATHEXT, ".COM;.EXE;.BAT;.CMD");
  });

  it("windowsEnvFrom still populates core Windows variables when cmd.exe set output is empty", () => {
    const nativeEnv: Record<string, string> = {
      Path: "C:\\Users\\测试\\.local\\bin",
      USERPROFILE: "C:\\Users\\测试",
      TEMP: "C:\\Users\\测试\\AppData\\Local\\Temp",
    };
    const env = windowsEnvFrom("", {
      exists: (k) => Object.prototype.hasOwnProperty.call(nativeEnv, k),
      get: (k) => nativeEnv[k] ?? "",
    });
    assert.equal(env.USERPROFILE, "C:\\Users\\测试");
    assert.equal(env.HOME, "C:\\Users\\测试");
    assert.equal(env.PATH, "C:\\Users\\测试\\.local\\bin");
    assert.equal(env.TEMP, "C:\\Users\\测试\\AppData\\Local\\Temp");
  });

  it("windowsPathSearch probes executable extensions and finds .exe and .cmd under non-ASCII paths", async () => {
    const unicodeHome = "C:\\Users\\张三";
    const files: Record<string, string> = {
      "zotero-cli.exe": `${unicodeHome}\\.local\\bin\\zotero-cli.exe`,
      "codex.cmd": `${unicodeHome}\\AppData\\Roaming\\npm\\codex.cmd`,
    };
    const probed: string[] = [];
    const search = async (candidate: string): Promise<string> => {
      probed.push(candidate);
      if (files[candidate]) return files[candidate]!;
      throw new Error("ENOENT");
    };

    assert.equal(await windowsPathSearch(search, "zotero-cli", { PATH: "" }), `${unicodeHome}\\.local\\bin\\zotero-cli.exe`);
    assert.equal(await windowsPathSearch(search, "codex", { PATH: "" }), `${unicodeHome}\\AppData\\Roaming\\npm\\codex.cmd`);
    assert.equal(await windowsPathSearch(search, "missing-tool", { PATH: "" }), null);
    assert.ok(!probed.includes("codex"), "must not probe extensionless npm shim");
  });

  it("findBinary uses spawner.pathSearch on Windows without invoking where.exe, forwarding extraDirs", async () => {
    const unicodeHome = "C:\\Users\\张三";
    let whereCalled = false;
    const seenPaths: string[] = [];
    const spawner: Spawner = {
      windows: true,
      spawn: () => { throw new Error("not used"); },
      run: async () => {
        whereCalled = true;
        return { code: 1, stdout: "", stderr: "" };
      },
      baseEnv: async () => ({}),
      pathSearch: async (name, env) => {
        seenPaths.push(env.PATH ?? "");
        if (name === "zotero-cli" && (env.PATH ?? "").includes(`${unicodeHome}\\.local\\bin`)) {
          return `${unicodeHome}\\.local\\bin\\zotero-cli.exe`;
        }
        if (name === "codex") return `${unicodeHome}\\AppData\\Roaming\\npm\\codex.cmd`;
        return null;
      },
    };

    const zoteroCli = await findBinary(spawner, { PATH: "C:\\Program Files\\nodejs" }, "zotero-cli", [`${unicodeHome}/.local/bin`]);
    const codex = await findBinary(spawner, { PATH: `${unicodeHome}\\AppData\\Roaming\\npm` }, "codex");

    assert.equal(whereCalled, false);
    assert.equal(zoteroCli, `${unicodeHome}\\.local\\bin\\zotero-cli.exe`);
    assert.equal(codex, `${unicodeHome}\\AppData\\Roaming\\npm\\codex.cmd`);
    assert.ok(seenPaths[0]!.includes(`${unicodeHome}\\.local\\bin`));
  });

  it("windowsPathSearch searches past PATH entries that Gecko's pathSearch throws on (#949)", async () => {
    // As in Zotero: PathUtils.join rejects the first entry that is not an absolute directory, ending the search.
    const search = async (candidate: string, env: Record<string, string>): Promise<string> => {
      for (const dir of env.PATH!.split(";")) {
        if (!/^[A-Za-z]:\\[^"/]*$/.test(dir)) throw new Error("PathUtils.join: PathUtils does not support empty paths");
        if (dir === "C:\\Program Files\\nodejs" && candidate === "node.exe") return `${dir}\\${candidate}`;
      }
      throw new Error("not found");
    };
    const path = 'C:\\Windows;;.; ;"C:/Program Files/nodejs";';

    assert.equal(await windowsPathSearch(search, "node", { PATH: path }), "C:\\Program Files\\nodejs\\node.exe");
  });
});
