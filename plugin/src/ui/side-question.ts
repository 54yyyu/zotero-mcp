// A separate, short-lived conversation. Only completed exchanges are sent with the next question.
import { language, t } from "../i18n.ts";
import type { ContextChip, PanelHost, SideQuestion } from "../types.ts";
import { CHIP_ICON, env, h, icon, setKids } from "./dom.ts";
import { dropAttachments, fileChips, pickFiles } from "./attachments.ts";
import { MdView } from "./mdview.ts";
import { STYLES } from "./styles.ts";
import { SIDE_STYLES } from "./styles-side.ts";

interface Options {
  win: Window;
  host: PanelHost;
  theme: string;
  selection: boolean;
  agy?: boolean;
  context: string;
  ask(history: SideQuestion["history"], question: string, signal: AbortSignal, attachments: ContextChip[]): Promise<string>;
  open(target: string): void;
}

export function openSideQuestion(o: Options): void {
  const { win } = o;
  if (win.closed) return;
  // Zotero may first give us an uninitialized document. As in the image viewer,
  // append XHTML nodes to the child without changing the main panel's shared env.
  if (win.document.readyState !== "complete") {
    win.addEventListener("load", () => openSideQuestion(o), { once: true });
    return;
  }
  const doc = win.document;
  doc.title = t("side.ask");
  const source = h("details.side-context", null,
    h("summary", null, icon("chev"), h("strong", null, t(o.selection ? "side.selection" : "side.turn")),
      h("span.side-context__preview", null, o.context.trim().slice(0, 160))),
    h("div.side-context__text", null, o.context));
  const log = h("div.side-log", { role: "log", "aria-live": "polite", tabindex: "0" });
  const input = h("textarea.cin.side-input", { rows: "1", "aria-label": t("side.ask"), placeholder: t("side.placeholder") }) as HTMLTextAreaElement;
  const send = h("button.send.side-send", { type: "button" }) as HTMLButtonElement;
  const add = h("button.iconbtn.side-add", { type: "button", title: t("attach.add"), "aria-label": t("attach.add") }, icon("plus")) as HTMLButtonElement;
  const chips = h("div.cchips.side-chips", { hidden: true });
  const hint = h("div.side-hint", { hidden: true }, t("side.attached"));
  const status = h("div.side-status", { role: "status", hidden: true });
  const composer = h("div.side-compose", null, status, hint, chips, h("div.side-controls", null, add, input, send));
  const app = h("div.zmc.side-question", { "data-theme": o.theme, lang: language() },
    source, h("div.side-hint", null, t(o.agy ? "side.agyHint" : "side.hint")), log, composer);
  (doc.body ?? doc.documentElement).append(h("style", { text: STYLES + SIDE_STYLES }), app);

  const history: SideQuestion["history"] = [];
  const attachments: ContextChip[] = [];
  let reading = false;
  let active: AbortController | null = null;
  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    active?.abort();
    attachments.length = 0;
    history.length = 0;
    app.replaceChildren();
  };
  win.addEventListener("pagehide", dispose, { once: true });
  win.addEventListener("unload", dispose, { once: true });

  function canSend(): boolean {
    return !reading && status.hidden && (!!input.value.trim() || attachments.length > 0);
  }
  function sync(): void {
    const busy = !!active;
    send.classList.toggle("side-stop", busy);
    send.classList.toggle("send--stop", busy);
    add.disabled = reading;
    send.disabled = !busy && !canSend();
    send.title = busy ? t("composer.stopTip") : t("composer.sendTip", { keys: "Enter" });
    send.setAttribute("aria-label", t(busy ? "composer.stop" : "keys.send"));
    setKids(send, icon(busy ? "stop" : "send"));
  }
  function resize(): void {
    input.style.height = "auto";
    input.style.height = input.scrollHeight + "px";
    send.disabled = !active && !canSend();
  }
  function tag(c: ContextChip, removable: boolean): HTMLElement {
    const picture = c.image && /^[a-zA-Z0-9+/]+={0,2}$/.test(c.image.data)
      ? h("img.side-preview", { src: "data:image/png;base64," + c.image.data, alt: "" }) : null;
    return h("span.chip", { title: c.label }, h("span.chip__main", null,
      picture ?? h("span.chip__i", null, icon(CHIP_ICON[c.kind] ?? "file")), h("span.chip__t", null, c.label)),
      removable && h("button.chip__btn.chip__x", { type: "button", "aria-label": t("chip.remove", { label: c.label }),
        title: t("common.remove"), onclick: () => {
          const i = attachments.indexOf(c);
          if (i >= 0) attachments.splice(i, 1);
          renderChips();
          input.focus();
        } }, icon("close")));
  }
  function renderChips(): void {
    chips.hidden = hint.hidden = !attachments.length;
    setKids(chips, ...attachments.map(c => tag(c, true)));
    sync();
  }
  async function attach(load: () => Promise<ContextChip[]>): Promise<void> {
    if (disposed || reading) return;
    reading = true;
    status.hidden = false;
    status.textContent = t("attach.reading");
    sync();
    try {
      const added = await load();
      if (disposed) return;
      if (o.agy && added.some(c => c.image)) throw new Error(t("side.noImages"));
      for (const c of added) {
        const i = attachments.findIndex(old => old.id === c.id);
        if (i < 0) attachments.push(c);
        else attachments[i] = c;
      }
      status.hidden = true;
    } catch (e) {
      setKids(status, h("span", null, e instanceof Error ? e.message : t("attach.failed")),
        h("button.chip__btn", { type: "button", "aria-label": t("common.dismiss"), onclick: () => {
          status.hidden = true;
          sync();
          input.focus();
        } }, icon("close")));
    } finally {
      reading = false;
      if (!disposed && !win.closed) { renderChips(); input.focus(); }
    }
  }
  add.addEventListener("click", () => void attach(async () => {
    const files = await pickFiles(doc, o.host);
    return disposed ? [] : fileChips(files, o.host, attachments, true);
  }));
  input.addEventListener("paste", e => {
    const files = Array.from(e.clipboardData?.files ?? []);
    if (!files.length) return;
    e.preventDefault();
    void attach(() => fileChips(files, o.host, attachments, true));
  });
  app.addEventListener("dragover", e => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    composer.classList.add("side-drop");
  });
  app.addEventListener("dragleave", e => {
    if (!app.contains(e.relatedTarget as Node | null)) composer.classList.remove("side-drop");
  });
  app.addEventListener("drop", e => {
    e.preventDefault();
    composer.classList.remove("side-drop");
    const data = e.dataTransfer;
    if (data) void attach(() => dropAttachments(data, o.host, attachments, true));
  });
  function submit(): void {
    if (canSend()) void ask(input.value.trim() || t("attach.describe"), attachments.slice());
  }
  async function ask(question: string, files: ContextChip[], retry?: HTMLElement): Promise<void> {
    if (!question || active || disposed || reading) return;
    const request = new env.win.AbortController();
    active = request;
    if (!retry) {
      log.querySelector(".side-retry")?.remove();
      log.append(h("div.ubub.side-user", null,
        files.length > 0 && h("div.cchips", null, ...files.map(c => tag(c, false))), h("div.ubub__text", null, question)));
      input.value = "";
      resize();
    }
    const row = retry ?? h("div.side-answer");
    setKids(row, h("span.side-pending", { role: "status" }, t("common.working")));
    if (!retry) log.append(row);
    sync();
    input.focus();
    log.scrollTop = log.scrollHeight;
    try {
      const answer = await o.ask(history.slice(), question, request.signal, files);
      if (disposed || win.closed) return;
      if (request.signal.aborted || !answer.trim()) throw new Error();
      const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 8;
      const md = new MdView({ open: o.open });
      setKids(row, md.el);
      md.set(answer, false);
      history.push({ question, answer });
      // Show the beginning of a long answer without moving a reader who scrolled up.
      if (follow) log.scrollTop += Math.max(0, row.getBoundingClientRect().top - log.getBoundingClientRect().top - 12);
    } catch (error) {
      if (disposed || win.closed) return;
      // Errors from the host and the panel can come from different JS globals.
      const message = (error as { message?: unknown } | null)?.message;
      const stopped = request.signal.aborted || message === "side.cancelled";
      const unsupported = message === "side.unsupported" || message === "side.noImages";
      setKids(row, h("div.side-error", { role: "status" },
        t(stopped ? "stop.cancelled" : unsupported ? message : "side.failed"),
        !unsupported && h("button.lnk.side-retry", { type: "button", onclick: () => void ask(question, files, row) }, t("common.tryAgain"))));
    } finally {
      active = null;
      if (!disposed && !win.closed) sync();
    }
  }
  input.addEventListener("input", resize);
  input.addEventListener("keydown", e => {
    if (e.isComposing || e.keyCode === 229 || e.key !== "Enter" || e.shiftKey) return;
    e.preventDefault();
    submit();
  });
  send.addEventListener("click", () => {
    if (active) active.abort();
    else submit();
  });
  win.addEventListener("keydown", e => {
    if (active && e.key === "Escape" && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      active.abort();
    }
  });
  win.addEventListener("resize", resize);
  sync();
  input.focus();
}
