import type { ContextChip } from "../types.ts";
import { t } from "../i18n.ts";

/** Keep the native dialog attached to the right window, including a detached follow-up. */
export async function pickFiles(doc: Document): Promise<File[]> {
  const owner = doc.defaultView as any;
  const fp = Cc["@mozilla.org/filepicker;1"].createInstance(Ci.nsIFilePicker);
  fp.init(owner.browsingContext, t("attach.add"), Ci.nsIFilePicker.modeOpenMultiple);
  fp.appendFilter(t("attach.add"), "*.png; *.jpg; *.jpeg; *.webp; *.gif; *.bmp; *.avif; *.pdf; *.txt; *.md; *.markdown; *.csv; *.tsv; *.json; *.jsonl; *.tex; *.log; *.bib; *.xml; *.yaml; *.yml; *.rst");
  fp.appendFilters(Ci.nsIFilePicker.filterAll);
  const result = await new Promise<number>(resolve => fp.open(resolve));
  if (result !== Ci.nsIFilePicker.returnOK || owner.closed) return [];
  const files: File[] = [];
  const it = fp.files;
  while (it.hasMoreElements()) {
    const file = it.getNext().QueryInterface(Ci.nsIFile);
    files.push(await owner.File.createFromNsIFile(file));
  }
  return files;
}

/** The CLI requires paths. Stage only normalized PNGs, outside the chat folder, with opaque names. */
export async function stageImages(win: Window, images: NonNullable<ContextChip["image"]>[]) {
  const dir = PathUtils.join(PathUtils.tempDir, "zotero-aside-" + Services.uuid.generateUUID().toString());
  await IOUtils.makeDirectory(dir, { ignoreExisting: false, permissions: 0o700 });
  const paths: string[] = [];
  const cleanup = async () => {
    await IOUtils.remove(dir, { recursive: true, ignoreAbsent: true });
  };
  try {
    for (const image of images) {
      if (image.mime !== "image/png" || !image.data.startsWith("iVBORw0KGgo")) throw new Error("Invalid PNG");
      const raw = win.atob(image.data);
      const data = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) data[i] = raw.charCodeAt(i);
      const path = PathUtils.join(dir, String(paths.length + 1) + ".png");
      await IOUtils.write(path, data, { mode: "create" });
      paths.push(path);
    }
    return { paths, cleanup };
  } catch (e) {
    await cleanup();
    throw e;
  }
}
