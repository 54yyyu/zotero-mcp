// Local image references in an assistant answer are untrusted. Only return
// image data to the panel, never an address the privileged window can open.
import { t } from "../i18n.ts";

const MAX_BYTES = 16 * 1024 * 1024;

function check(ok: unknown): asserts ok {
  if (!ok) throw new Error(t("image.bad"));
}

function location(cwd: string, target: string) {
  // Decode once, before checking segments. A URL parser would erase "..".
  const win = Services.appinfo.OS === "WINNT";
  const slash = (s: string) => s.replace(/\\/g, "/");
  const fold = (s: string) => win ? slash(s).toLowerCase() : s;
  const root = slash(cwd).replace(/\/$/, "");
  check((win ? /^[a-z]:\/[^/]/i : /^\/[^/]/).test(root));
  check(!/(?:^|\/)\.{1,2}(?:\/|$)|[\x00-\x1f:]/.test(root.slice(win ? 2 : 0)));
  check(target.length <= 4096);
  let path = slash(decodeURIComponent(target.replace(/^file:\/\/(?=\/)/i, "")));
  if (win) path = path.replace(/^\/(?=[a-z]:\/)/i, "");
  if (path.startsWith("/") || /^[a-z]:/i.test(path)) {
    check(fold(path).startsWith(fold(root) + "/"));
    path = path.slice(root.length + 1);
  }
  const parts = path.replace(/^\.\//, "").split("/");
  check(parts.length <= 32 && parts.every(p => p && !/[\x00-\x1f\x7f-\x9f\u2028\u2029<>:"|?#*]|[ .]$|%[a-f\d]{2}/i.test(p)
    && !/^(?:con|prn|aux|nul|conin\$|conout\$|com[\d¹²³]|lpt[\d¹²³]) *(?:\.|$)/i.test(p)));
  const ext = /\.(png|jpe?g|webp)$/i.exec(path)?.[1]?.toLowerCase();
  check(ext);
  return { root: win ? root.replace(/\//g, "\\") : root, parts, fold, mime: "image/" + (ext === "jpg" ? "jpeg" : ext) };
}

/** Require a plain file reached through real directories, including on a second request for the full image. */
async function read(ref: ReturnType<typeof location>): Promise<Uint8Array> {
  const { root, parts, fold } = ref;
  let path = root, size = 0;
  for (let i = 0; i <= parts.length; i++) {
    if (i) path = PathUtils.join(path, parts[i - 1]);
    const file = Zotero.File.pathToFile(path);
    check(!file.isSymlink());
    const info = await IOUtils.stat(path, { followSymlinks: false });
    check(i < parts.length ? info.type === "directory" : info.type === "regular" && file.isFile());
    file.normalize();
    check(fold(file.path) === fold(path));
    size = info.size;
  }
  check(size > 0 && size <= MAX_BYTES);
  const bytes: Uint8Array = await IOUtils.read(path, { maxBytes: size + 1 });
  check(bytes.length === size);
  return bytes;
}

/** Bound decoded memory before creating a bitmap, including for a small compressed file. */
function dimensions(bytes: Uint8Array, mime: string): [number, number] {
  const b = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (mime === "image/png") {
    check(b.getUint32(0) === 0x89504e47 && b.getUint32(4) === 0x0d0a1a0a && b.getUint32(8) === 13 && b.getUint32(12) === 0x49484452);
    return [b.getUint32(16), b.getUint32(20)];
  }
  if (mime === "image/webp") {
    check(b.getUint32(0) === 0x52494646 && b.getUint32(4, true) + 8 === bytes.length && b.getUint32(8) === 0x57454250);
    switch (b.getUint32(12)) {
      case 0x56503858: // VP8X
        return [1 + (b.getUint32(23, true) >>> 8), 1 + (b.getUint32(26, true) >>> 8)];
      case 0x5650384c: // VP8L
        return [1 + (b.getUint16(21, true) & 0x3fff), 1 + ((b.getUint32(21, true) >>> 14) & 0x3fff)];
      case 0x56503820: // VP8
        return [b.getUint16(26, true) & 0x3fff, b.getUint16(28, true) & 0x3fff];
    }
  } else if (b.getUint16(0) === 0xffd8) {
    // JPEG: skip metadata up to the baseline or progressive frame header.
    for (let i = 2; i + 9 <= bytes.length && bytes[i++] === 0xff;) {
      while (bytes[i] === 0xff) i++;
      const marker = bytes[i++]!;
      const size = b.getUint16(i);
      check(size >= 2 && i + size <= bytes.length && marker !== 0xda && marker !== 0xd9);
      if (marker >= 0xc0 && marker <= 0xc2) return [b.getUint16(i + 5), b.getUint16(i + 3)];
      i += size;
    }
  }
  throw new Error(t("image.bad"));
}

function pixels(bytes: Uint8Array, mime: string): number {
  const [w, h] = dimensions(bytes, mime);
  check(w && h && Math.max(w, h) <= 16384 && w * h <= 64_000_000);
  return w * h;
}

/** Mirror Zotero's reader: put an imgIContainer on the native clipboard at original resolution. */
export function copyChatImage(src: string): void {
  check(src.length <= 24 + 4 * Math.ceil(MAX_BYTES / 3));
  const data = /^data:(image\/(?:png|jpeg|webp));base64,([A-Za-z0-9+/]+={0,2})$/.exec(src);
  check(data);
  const mime = data[1]!;
  const raw = Zotero.getMainWindow().atob(data[2]);
  check(raw.length <= MAX_BYTES);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const count = pixels(bytes, mime);
  const image = Cc["@mozilla.org/image/tools;1"].getService(Ci.imgITools).decodeImageFromArrayBuffer(bytes.buffer, mime);
  check(image.width * image.height === count);
  const transfer = Cc["@mozilla.org/widget/transferable;1"].createInstance(Ci.nsITransferable);
  const type = "application/x-moz-nativeimage";
  transfer.init(null);
  transfer.addDataFlavor(type);
  transfer.setTransferData(type, image);
  Services.clipboard.setData(transfer, null, Ci.nsIClipboard.kGlobalClipboard);
}

export async function chatImage(cwd: string, target: string, full: boolean, win = Zotero.getMainWindow()): Promise<string> {
  const ref = location(cwd, target);
  const bytes = await read(ref);
  const count = pixels(bytes, ref.mime);
  const blob = new win.Blob([bytes], { type: ref.mime });
  const bmp = await win.createImageBitmap(blob);
  try {
    check(bmp.width * bmp.height === count); // JPEG orientation can exchange the axes
    if (!full) {
      const canvas = win.document.createElementNS("http://www.w3.org/1999/xhtml", "canvas");
      const scale = Math.min(1, 1000 / Math.max(bmp.width, bmp.height));
      canvas.width = Math.max(1, Math.round(bmp.width * scale));
      canvas.height = Math.max(1, Math.round(bmp.height * scale));
      canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/png");
    }
  } finally { bmp.close(); }
  return new Promise((resolve, reject) => {
    const reader = new win.FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reader.onabort = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}
