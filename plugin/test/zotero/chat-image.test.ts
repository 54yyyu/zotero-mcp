import { test } from "node:test";
import assert from "node:assert/strict";
import { win32, posix } from "node:path";
import { chatImage, copyChatImage } from "../../src/zotero/chat-image.ts";

const root = "C:\\Paper Lab\\Zotero-Agent";
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64");

// No I/O or real user directories. Fake just the Gecko calls, including
// decoder failure after a file has passed the lightweight header check.
function setup(bytes = png, windows = true) {
  const env = {
    stat: [] as string[], reads: [] as string[], link: "", redirect: "", reparse: "",
    size: bytes.length, decodes: 0, bad: false, closed: 0, width: 1, height: 1,
    canvas: {
      width: 0, height: 0,
      getContext: () => ({ drawImage() {} }),
      toDataURL: (mime: string) => "data:" + mime + ";base64,AAAA",
    },
  };
  const win = {
    Blob,
    FileReader: class {
      result = "";
      onload!: () => void;
      async readAsDataURL(blob: Blob) {
        this.result = "data:" + blob.type + ";base64," + Buffer.from(await blob.arrayBuffer()).toString("base64");
        this.onload();
      }
    },
    async createImageBitmap(blob: Blob) {
      env.decodes++;
      assert.equal(blob.size, bytes.length);
      if (env.bad) throw new Error("decode failed");
      return { width: env.width, height: env.height, close() { env.closed++; } };
    },
    document: { createElementNS: () => env.canvas },
  };
  const isFile = (p: string) => /\.(png|jpe?g|webp)$/i.test(p);
  Object.assign(globalThis, {
    Services: { appinfo: { OS: windows ? "WINNT" : "Linux" } },
    PathUtils: windows ? win32 : posix,
    Zotero: {
      getMainWindow: () => win,
      File: { pathToFile: (path: string) => ({
        path, isSymlink: () => path === env.link, isFile: () => isFile(path),
        normalize() { if (path === env.redirect) this.path = "D:\\outside"; },
      }) },
    },
    IOUtils: {
      async stat(path: string, opts: { followSymlinks: boolean }) {
        assert.equal(opts.followSymlinks, false);
        env.stat.push(path);
        return { type: path === env.reparse ? "symlink" : isFile(path) ? "regular" : "directory", size: env.size };
      },
      async read(path: string, opts: { maxBytes: number }) {
        env.reads.push(path);
        assert.equal(opts.maxBytes, env.size + 1);
        return bytes.subarray(0, opts.maxBytes);
      },
    },
  });
  return env;
}

test("native, markdown and file-URI spellings resolve to the same file inside this chat", async () => {
  const env = setup();
  const relative = "output/论文 图 1.PNG";
  const absolute = root.replaceAll("\\", "/") + "/" + relative;
  for (const target of [relative, "./" + relative, relative.replaceAll("/", "\\"), encodeURI(relative), absolute,
    "/" + absolute, "file:///" + encodeURI(absolute), absolute.replace("C:/Paper Lab", "c:/paper lab")]) {
    assert.equal(await chatImage(root, target, true), "data:image/png;base64," + png.toString("base64"));
    assert.equal(env.reads.at(-1), win32.join(root, relative));
  }
  assert.equal(env.decodes, env.closed);
  await chatImage(root, relative, false);
  assert.equal(env.canvas.width, 1, "do not upscale small pictures");
  setup(png, false);
  await chatImage("/tmp/Study", "file:///tmp/Study/a.png", true);
  await assert.rejects(chatImage("/tmp/Study", "/tmp/study/a.png", true));
});

test("rejects traversal, network paths, devices, streams and non-image targets before touching the filesystem", async () => {
  const env = setup();
  for (const target of [
    "../private.png", "inner\\..\\x.png", "%2e%2E%2Fx.png", "%252e%252e/a.png", "%zz.png", "/share/foo.png",
    "C:/Paper Lab/Zotero-Agent2/x.png", "C:/Paper Lab/Zotero-Agent/../x.png", "D:/x.png", "C:foo.png",
    "\\\\host\\share\\x.png", "file://host/share/x.png", "//?/C:/Paper Lab/Zotero-Agent/x.png", "//./x.png",
    "https://a.example/x.png", "data:image/png;base64,xx.png", "folder./x.png", "x.png:stream.png", "nul.png",
    "aux/image.png", "LPT1.png", "foo.png.exe", "x.svg", "a.jpg#x.png", "CON .png", "a%00b.png", "a%23b.png",
  ]) await assert.rejects(chatImage(root, target, false), target);
  for (const cwd of ["", "/", "C:/", "C:/work/../other", "\\\\host\\share", "relative"]) await assert.rejects(chatImage(cwd, "x.png", false));
  assert.deepEqual(env.stat, []);
  assert.deepEqual(env.reads, []);
});

test("checks every component again on click, including links, changed destinations and non-regular files", async () => {
  for (const field of ["link", "redirect", "reparse"] as const) {
    for (const part of ["", "output", "output/figure.png"]) {
      const env = setup();
      await chatImage(root, "output/figure.png", false);
      env[field] = win32.join(root, part);
      await assert.rejects(chatImage(root, "output/figure.png", true));
      assert.equal(env.reads.length, 1);
    }
  }
});

test("a 6100×7800 figure gets a proportional thumbnail, with byte-for-byte original data on click", async () => {
  const bytes = Buffer.alloc(4_754_198);
  png.copy(bytes);
  bytes.writeUInt32BE(6100, 16);
  bytes.writeUInt32BE(7800, 20);
  const env = setup(bytes);
  env.width = 6100; env.height = 7800;
  const path = "output/coast-study/Figure-1-zh.png";
  assert.equal(await chatImage(root, path, false), "data:image/png;base64,AAAA");
  assert.deepEqual([env.canvas.width, env.canvas.height], [Math.round(6100 * 1000 / 7800), 1000]);
  assert.equal((await chatImage(root, path, true)) === "data:image/png;base64," + bytes.toString("base64"), true);
  assert.equal(env.closed, 2);
});

test("rejects byte and pixel overflows, changed sizes, failed decodes and disguised files", async () => {
  const env = setup();
  env.size = 16 * 1024 * 1024 + 1;
  await assert.rejects(chatImage(root, "x.png", true));
  assert.equal(env.reads.length, 0);
  env.size = png.length - 1;
  await assert.rejects(chatImage(root, "x.png", true));
  env.size = png.length;
  await assert.rejects(chatImage(root, "x.jpg", true));
  assert.equal(env.decodes, 0);
  env.bad = true;
  await assert.rejects(chatImage(root, "x.png", true), /decode failed/);
  const big = Buffer.from(png);
  big.writeUInt32BE(8100, 16); big.writeUInt32BE(8100, 20);
  for (const bytes of [big, Buffer.from("<svg>not a PNG</svg>"), png.subarray(0, 10)]) {
    const bad = setup(bytes);
    await assert.rejects(chatImage(root, "x.png", false));
    assert.equal(bad.decodes, 0);
  }
});

test("JPEG and WebP headers must agree with their extension and the decoder", async () => {
  for (const [ext, header] of [
    ["jpeg", "ffd8ffe000040000ffc2000b080001000101011100ffd9"],
    ["webp", "524946461600000057454250565038580a00000000000000000000000000"],
  ] as const) {
    const bytes = Buffer.from(header, "hex");
    const env = setup(bytes);
    assert.equal(await chatImage(root, "x." + ext, true), "data:image/" + ext + ";base64," + bytes.toString("base64"));
    env.width = 2;
    await assert.rejects(chatImage(root, "x." + ext, false));
    assert.equal(env.closed, 2);
  }
});

function mockClipboard() {
  const image = { width: 1, height: 1 };
  const calls: unknown[] = [];
  const transfer = {
    init(ctx: unknown) { calls.push(["init", ctx]); },
    addDataFlavor(type: string) { calls.push(["flavor", type]); },
    setTransferData(type: string, value: unknown) { calls.push(["data", type, value]); },
  };
  const tools = {
    decodeImageFromArrayBuffer(buffer: ArrayBuffer, mime: string) {
      calls.push(["decode", Buffer.from(buffer), mime]);
      return image;
    },
  };
  Object.assign(globalThis, {
    Zotero: { getMainWindow: () => ({ atob }) },
    Ci: { imgITools: {}, nsITransferable: {}, nsIClipboard: { kGlobalClipboard: 7 } },
    Cc: {
      "@mozilla.org/image/tools;1": { getService: () => tools },
      "@mozilla.org/widget/transferable;1": { createInstance: () => transfer },
    },
    Services: { clipboard: { setData(...args: unknown[]) { calls.push(["write", ...args]); } } },
  });
  return { calls, image, transfer, tools };
}

test("copy transfers the original image bytes as a single native image flavor", () => {
  for (const [mime, bytes] of [
    ["image/png", png],
    ["image/jpeg", Buffer.from("ffd8ffe000040000ffc2000b080001000101011100ffd9", "hex")],
    ["image/webp", Buffer.from("524946461600000057454250565038580a00000000000000000000000000", "hex")],
  ] as const) {
    const { calls, image, transfer } = mockClipboard();
    const type = "application/x-moz-nativeimage";
    copyChatImage("data:" + mime + ";base64," + bytes.toString("base64"));
    assert.deepEqual(calls, [
      ["decode", bytes, mime], ["init", null], ["flavor", type], ["data", type, image], ["write", transfer, null, 7],
    ]);
  }
});

test("invalid or oversized images and decoder failures leave the clipboard alone", () => {
  const { calls, image, tools } = mockClipboard();
  const prefix = "data:image/png;base64,";
  const wide = Buffer.from(png);
  wide.writeUInt32BE(16385, 16);
  const large = Buffer.from(png);
  large.writeUInt32BE(8200, 16);
  large.writeUInt32BE(8200, 20);
  for (const src of [
    "file:///test.png", "https://example.org/test.jpg", "data:image/svg+xml;base64,AAAA",
    "data:image/jpeg;base64," + png.toString("base64"), prefix + "!!!!",
    prefix + wide.toString("base64"), prefix + large.toString("base64"), prefix + "A".repeat(23_000_000),
  ]) assert.throws(() => copyChatImage(src));
  assert.deepEqual(calls, []);
  image.width = 2;
  assert.throws(() => copyChatImage(prefix + png.toString("base64")));
  tools.decodeImageFromArrayBuffer = () => { throw new Error("decode failed"); };
  assert.throws(() => copyChatImage(prefix + png.toString("base64")), /decode failed/);
  assert.deepEqual(calls, [["decode", png, "image/png"]]);
});
