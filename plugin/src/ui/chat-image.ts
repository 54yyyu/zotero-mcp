import { t } from "../i18n.ts";
import { env, h } from "./dom.ts";

type Load = (target: string, full: boolean) => Promise<string>;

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

/** Neither a URL nor a host error becomes part of the rendered Markdown. */
export function chatImageCard(target: string, label: string, load: Load): HTMLElement {
  const title = !label.trim() || label === target || /[\\/]|file:|%2f|%5c/i.test(label) ? t("chatImage.open") : label.trim();
  const thumb = h("img.chat-image__thumb", { hidden: true, alt: "", decoding: "async" }) as HTMLImageElement;
  const status = h("span", { role: "status" }, t("common.loading"));
  const retry = h("span.chat-image__retry", { hidden: true }, t("common.tryAgain"));
  const card = h("button.chat-image", { type: "button", title: t("chatImage.open"), "aria-haspopup": "dialog" },
    thumb, h("span.chat-image__title", null, title), status, retry);
  const preview = () => {
    retry.hidden = true;
    status.textContent = t("common.loading");
    picture(thumb, false, () => load(target, false), () => card.isConnected,
      () => { status.hidden = true; },
      () => { status.textContent = t("chatImage.failed"); retry.hidden = false; });
  };
  card.addEventListener("click", () => {
    if (!retry.hidden) preview();
    else viewer(card, title, () => load(target, true));
  });
  const observer = new env.win.IntersectionObserver(([entry]) => {
    if (!card.isConnected) { observer.disconnect(); return; }
    if (entry?.isIntersecting) { observer.disconnect(); preview(); }
  }, { rootMargin: "96px" });
  observer.observe(card);
  return card;
}

function viewer(card: HTMLElement, title: string, read: () => Promise<string>): void {
  const action = (name: string, text: string, label: string, click: () => void) =>
    h("button.btn.btn--sm.chat-image-view__" + name, { type: "button", title: label, "aria-label": label, onclick: click }, text);
  const img = h("img.chat-image-view__image", { hidden: true, decoding: "async", alt: title }) as HTMLImageElement;
  const status = h("span", { role: "status" }, t("common.loading"));
  const retry = action("retry", t("common.tryAgain"), t("common.tryAgain"), start);
  const message = h("div.chat-image-view__message", null, status, retry);
  const stage = h("div.chat-image-view__stage", { tabindex: "0" }, message, img);
  const value = h("span.chat-image-view__scale");
  const tools = h("div.chat-image-view__tools", { hidden: true },
    action("zoom-out", "−", t("chatImage.zoomOut"), () => zoom(scale / 1.4)), value,
    action("zoom-in", "+", t("chatImage.zoomIn"), () => zoom(scale * 1.4)),
    action("actual", "1:1", t("chatImage.actual"), () => zoom(1)),
    action("fit", t("chatImage.fit"), t("chatImage.fit"), () => zoom(0)));
  const close = action("close", "×", t("common.done"), () => dialog.close());
  const dialog = h("dialog.chat-image-view", { "aria-label": title },
    h("div.chat-image-view__bar", null, tools, close), stage) as HTMLDialogElement;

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
    picture(img, true, read, () => card.isConnected && dialog.open && dialog.isConnected,
      () => { message.hidden = true; tools.hidden = false; zoom(0); },
      () => { status.textContent = t("chatImage.failed"); retry.hidden = false; });
  }
  const observer = new env.win.ResizeObserver(() => {
    if (!dialog.isConnected) dispose();
    else if (fitting && !img.hidden && stage.clientWidth) zoom(0);
  });
  function dispose(): void {
    observer.disconnect();
    img.removeAttribute("src");
    dialog.remove();
  }
  dialog.addEventListener("close", dispose);
  dialog.addEventListener("keydown", (event) => {
    event.stopPropagation();
    if (event.key === "Escape") { event.preventDefault(); dialog.close(); }
  });
  dialog.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
  // Keeping the dialog in this message also removes it on conversation changes.
  card.after(dialog);
  dialog.showModal();
  observer.observe(stage);
  start();
}
