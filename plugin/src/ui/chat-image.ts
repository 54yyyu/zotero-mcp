import { t } from "../i18n.ts";
import { env, h } from "./dom.ts";
import { STYLES } from "./styles.ts";

export interface ImageActions {
  load?(target: string, full: boolean): Promise<string>;
  copy?(src: string): void;
  open(): Window;
}

// Preparing even a thumbnail can decode a whole page in the host. Let one image at a
// time reach the decoder, with an explicit request for the original ahead of previews.
const queue: (() => Promise<void>)[] = [];
let running = false;
async function enqueue(full: boolean, job: () => Promise<void>): Promise<void> {
  if (full) queue.unshift(job); else queue.push(job);
  if (running) return;
  running = true;
  try { while (queue.length) await queue.shift()!(); }
  finally { running = false; }
}

function picture(img: HTMLImageElement, full: boolean, read: () => Promise<string>,
  alive: () => boolean, ready: () => void, failed: () => void): void {
  void enqueue(full, async () => {
    if (!alive()) return;
    try {
      const src = await read();
      if (!alive()) return;
      if (!/^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}$/.test(src)) throw new Error();
      img.src = src;
      await img.decode();
      if (!alive()) { img.removeAttribute("src"); return; }
      img.hidden = false;
      ready();
    } catch {
      img.removeAttribute("src");
      if (alive()) failed(); // Host errors may include private file names.
    }
  });
}

function copyButton(name: string, src: () => Promise<string>, copy: ImageActions["copy"]): HTMLButtonElement {
  const label = t("diagram.copy");
  const b = h("button.btn.btn--sm." + name, { type: "button", "aria-live": "polite", hidden: !copy }, label) as HTMLButtonElement;
  b.addEventListener("click", async () => {
    if (!copy || b.disabled) return;
    b.disabled = true;
    b.textContent = t("common.loading");
    try {
      const data = await src();
      if (!b.isConnected || b.ownerDocument.defaultView?.closed) return;
      copy(data);
      b.textContent = t("common.copied");
    } catch { b.textContent = t("diagram.failed"); }
    finally {
      env.win.setTimeout(() => { b.textContent = label; b.disabled = false; }, 1500);
    }
  });
  return b;
}

/** Neither a URL nor a host error becomes part of the rendered Markdown. */
export function chatImageCard(label: string, load: (full: boolean) => Promise<string>, actions: ImageActions): HTMLElement {
  const title = !label.trim() || /[\\/]|file:|%2f|%5c/i.test(label) ? t("chatImage.open") : label.trim();
  const thumb = h("img.chat-image__thumb", { hidden: true, alt: "", decoding: "async" }) as HTMLImageElement;
  const status = h("span", { role: "status" }, t("common.loading"));
  const retry = h("span.chat-image__retry", { hidden: true }, t("common.tryAgain"));
  const card = h("button.chat-image", { type: "button", title: t("chatImage.open") },
    thumb, h("span.chat-image__title", null, title), status, retry);
  const copy = copyButton("chat-image__copy", () => load(true), actions.copy);
  copy.hidden = true;
  const preview = () => {
    retry.hidden = true;
    status.textContent = t("common.loading");
    picture(thumb, false, () => load(false), () => card.isConnected,
      () => { status.hidden = true; copy.hidden = !actions.copy; },
      () => { status.textContent = t("chatImage.failed"); retry.hidden = false; });
  };
  card.addEventListener("click", () => {
    if (!retry.hidden) preview();
    else {
      status.hidden = true;
      try { viewer(actions.open(), card.closest(".zmc")?.getAttribute("data-theme"), title, () => load(true), actions.copy); }
      catch { status.textContent = t("diagram.failed"); status.hidden = false; }
    }
  });
  const observer = new env.win.IntersectionObserver(([entry]) => {
    if (!card.isConnected) { observer.disconnect(); return; }
    if (entry?.isIntersecting) { observer.disconnect(); preview(); }
  }, { rootMargin: "96px" });
  observer.observe(card);
  return h("span.chat-image-card", null, card, copy);
}

// The viewer owns its image even after the originating chat is switched or closed.
function viewer(win: Window, theme: string | null | undefined, title: string, read: () => Promise<string>, copy: ImageActions["copy"]): void {
  // Zotero's openDialog may initially return an uninitialized document.
  if (win.document.readyState !== "complete") {
    win.addEventListener("load", () => viewer(win, theme, title, read, copy), { once: true });
    return;
  }
  const doc = win.document;
  doc.title = title;
  const action = (name: string, text: string, label: string, click: () => void) =>
    h("button.btn.btn--sm.chat-image-view__" + name, { type: "button", title: label, "aria-label": label, onclick: click }, text);
  const img = h("img.chat-image-view__image", { hidden: true, decoding: "async", alt: title }) as HTMLImageElement;
  const status = h("span", { role: "status" }, t("common.loading"));
  const retry = action("retry", t("common.tryAgain"), t("common.tryAgain"), start);
  const message = h("div.chat-image-view__message", null, status, retry);
  const stage = h("div.chat-image-view__stage", { tabindex: "0" }, message, img);
  const value = h("span.chat-image-view__scale");
  const copyBtn = copyButton("chat-image-view__copy", async () => img.src, copy);
  const tools = h("div.chat-image-view__tools", { hidden: true },
    action("zoom-out", "−", t("chatImage.zoomOut"), () => zoom(scale / 1.4)), value,
    action("zoom-in", "+", t("chatImage.zoomIn"), () => zoom(scale * 1.4)),
    action("actual", "1:1", t("chatImage.actual"), () => zoom(1)),
    action("fit", t("chatImage.fit"), t("chatImage.fit"), () => zoom(0)), copyBtn);
  const close = action("close", "×", t("common.done"), () => win.close());
  const view = h("div.chat-image-view", { "aria-label": title },
    h("div.chat-image-view__bar", null, tools, close), stage);

  let scale = 1, fitting = true;
  function zoom(next: number): void {
    const w = img.naturalWidth, h = img.naturalHeight;
    // Keep the same point under the centre while zooming, even with a letterboxed image.
    const x = (stage.scrollLeft + stage.clientWidth / 2) / stage.scrollWidth;
    const y = (stage.scrollTop + stage.clientHeight / 2) / stage.scrollHeight;
    fitting = !next;
    const fit = Math.min(1, stage.offsetWidth / w, stage.offsetHeight / h);
    scale = fitting ? fit : Math.min(4, Math.max(fit / 4, next));
    img.style.width = Math.max(1, Math.floor(w * scale)) + "px";
    img.style.height = Math.max(1, Math.floor(h * scale)) + "px";
    value.textContent = Math.round(scale * 1000) / 10 + "%";
    stage.scrollLeft = x * stage.scrollWidth - stage.clientWidth / 2;
    stage.scrollTop = y * stage.scrollHeight - stage.clientHeight / 2;
  }

  function start(): void {
    retry.hidden = true;
    status.textContent = t("common.loading");
    picture(img, true, read, () => !win.closed && view.isConnected,
      () => { message.hidden = true; tools.hidden = false; zoom(0); },
      () => { status.textContent = t("chatImage.failed"); retry.hidden = false; });
  }
  win.addEventListener("resize", () => {
    if (fitting && !img.hidden && stage.clientWidth) zoom(0);
  });
  win.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { event.preventDefault(); win.close(); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "c" && !copyBtn.hidden && !img.hidden) {
      event.preventDefault();
      copyBtn.click();
    }
  });
  const app = h("div.zmc", { "data-theme": theme }, view);
  (doc.body ?? doc.documentElement).append(h("style", { text: STYLES }), app);
  app.style.cssText = "position:fixed;inset:0";
  start();
}
