// Pictures the user pastes or drops on the composer (a screenshot, a figure saved from the web) become image chips.
// Each is redrawn as a PNG no longer than 1568 px on its long edge: what a Claude-class model sees anyway
// (economy.ts imageTokens), so a 5K screenshot does not ride along as 10 MB of base64.
import type { ContextChip } from "../types.ts";
import { env } from "./dom.ts";
import { t } from "../i18n.ts";

const MAX_EDGE = 1568;
let seq = 0;

async function toPng(file: File): Promise<string> {
  const bmp = await env.win.createImageBitmap(file);
  const k = Math.min(1, MAX_EDGE / Math.max(bmp.width, bmp.height));
  const canvas = env.doc.createElementNS("http://www.w3.org/1999/xhtml", "canvas") as HTMLCanvasElement;
  canvas.width = Math.max(1, Math.round(bmp.width * k));
  canvas.height = Math.max(1, Math.round(bmp.height * k));
  try { canvas.getContext("2d")!.drawImage(bmp, 0, 0, canvas.width, canvas.height); }
  finally { bmp.close(); }
  return canvas.toDataURL("image/png").split(",")[1] ?? "";
}

export async function imageChip(file: File, name: string): Promise<ContextChip> {
  const data = await toPng(file);
  if (!data) throw new Error("attach.failed");
  const label = /^image\.\w+$/i.test(name) ? t("chip.image") : name;
  return { id: `image:${++seq}`, kind: "image", label, auto: false, pinned: false, ref: { libraryID: 0 }, image: { mime: "image/png", data } };
}
