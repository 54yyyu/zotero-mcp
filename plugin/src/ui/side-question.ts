// A separate, short-lived conversation. Only completed exchanges are sent with the next question.
import { language, t } from "../i18n.ts";
import type { SideQuestion } from "../types.ts";
import { env, h, icon, setKids } from "./dom.ts";
import { MdView } from "./mdview.ts";
import { STYLES } from "./styles.ts";
import { SIDE_STYLES } from "./styles-side.ts";

interface Options {
  win: Window;
  theme: string;
  selection: boolean;
  agy?: boolean;
  context: string;
  ask(history: SideQuestion["history"], question: string, signal: AbortSignal): Promise<string>;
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
  const app = h("div.zmc.side-question", { "data-theme": o.theme, lang: language() },
    source, h("div.side-hint", null, t(o.agy ? "side.agyHint" : "side.hint")), log, h("div.side-compose", null, input, send));
  (doc.body ?? doc.documentElement).append(h("style", { text: STYLES + SIDE_STYLES }), app);

  const history: SideQuestion["history"] = [];
  let active: AbortController | null = null;
  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    active?.abort();
    history.length = 0;
    app.replaceChildren();
  };
  win.addEventListener("pagehide", dispose, { once: true });
  win.addEventListener("unload", dispose, { once: true });

  function sync(): void {
    const busy = !!active;
    send.classList.toggle("side-stop", busy);
    send.classList.toggle("send--stop", busy);
    send.disabled = !busy && !input.value.trim();
    send.title = busy ? t("composer.stopTip") : t("composer.sendTip", { keys: "Enter" });
    send.setAttribute("aria-label", t(busy ? "composer.stop" : "keys.send"));
    setKids(send, icon(busy ? "stop" : "send"));
  }
  function resize(): void {
    input.style.height = "auto";
    input.style.height = input.scrollHeight + "px";
    send.disabled = !active && !input.value.trim();
  }
  async function ask(question: string, retry?: HTMLElement): Promise<void> {
    if (!question || active || disposed) return;
    const request = new env.win.AbortController();
    active = request;
    if (!retry) {
      log.querySelector(".side-retry")?.remove();
      log.append(h("div.ubub.side-user", null, h("div.ubub__text", null, question)));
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
      const answer = await o.ask(history.slice(), question, request.signal);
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
      const unsupported = message === "side.unsupported";
      setKids(row, h("div.side-error", { role: "status" },
        t(stopped ? "stop.cancelled" : unsupported ? "side.unsupported" : "side.failed"),
        !unsupported && h("button.lnk.side-retry", { type: "button", onclick: () => void ask(question, row) }, t("common.tryAgain"))));
    } finally {
      active = null;
      if (!disposed && !win.closed) sync();
    }
  }
  input.addEventListener("input", resize);
  input.addEventListener("keydown", e => {
    if (e.isComposing || e.keyCode === 229 || e.key !== "Enter" || e.shiftKey) return;
    e.preventDefault();
    void ask(input.value.trim());
  });
  send.addEventListener("click", () => {
    if (active) active.abort();
    else void ask(input.value.trim());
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
