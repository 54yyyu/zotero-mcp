// Each marker stores its question's position in the transcript. A visible preview can
// follow a streaming answer without rebuilding the list.
import { t } from "../i18n.ts";
import { clear, clip, env, h, nextId } from "./dom.ts";
import { AT_BOTTOM_PX } from "./follow.ts";
import type { Message } from "./transcript.ts";

/** Last question at or above the reading line. Only user rows need measuring, even in a long chat. */
export function turnAt(count: number, top: (index: number) => number, line: number): number {
  let lo = 0, hi = count;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (top(mid) <= line) lo = mid + 1;
    else hi = mid;
  }
  return count ? Math.max(0, lo - 1) : -1;
}

/** Only visible answer text belongs in the preview. Skip reasoning, tool payloads and permission requests. */
export function turnExcerpt(messages: readonly Message[], start: number): string {
  let text = "";
  for (let i = start + 1; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.role === "user") break;
    if (m.role !== "assistant") continue;
    for (const b of m.blocks) {
      if (b.type !== "text") continue;
      text += " " + b.text.slice(0, 512);
      if (text.length >= 512) break;
    }
    if (text.trim()) break;
  }
  return clip(text.replace(/^\s*#{1,6}\s+/gm, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/\*\*|__|`+/g, ""), 160);
}

export class TurnNav {
  readonly el = h("nav.turn-nav", { hidden: true, "aria-label": t("turnNav.label") });
  private question = h("div.turn-preview__question");
  private answer = h("div.turn-preview__answer");
  readonly preview = h("div.turn-preview", { id: nextId("turn-preview-"), hidden: true, role: "tooltip" }, this.question, this.answer);
  private feed: HTMLElement;
  private node: (id: string) => HTMLElement | undefined;
  private follow: (bottom: boolean) => void;
  private messages: readonly Message[] = [];
  private rows: { start: number; button: HTMLElement }[] = [];
  private current = -1;
  private tab = -1;
  private showing = -1;
  private seeking = -1;
  private atEnd = -1;
  private frame: number | null = null;

  constructor(feed: HTMLElement, node: TurnNav["node"], follow: TurnNav["follow"]) {
    this.feed = feed;
    this.node = node;
    this.follow = follow;
    feed.addEventListener("scroll", () => this.schedule(), { passive: true });
    feed.addEventListener("scrollend", () => this.settle());
    // Never correct a jump after the reader has taken control.
    for (const event of ["wheel", "pointerdown", "touchstart", "keydown"]) {
      feed.addEventListener(event, () => this.cancelSeek(), { passive: true });
    }
    const index = (e: Event) => Number((e.target as HTMLElement).dataset.turn) - 1;
    this.el.addEventListener("click", (e) => this.go(index(e)));
    this.el.addEventListener("keydown", (e) => this.key(e, index(e)));
    this.el.addEventListener("pointerover", (e) => { if (e.pointerType !== "touch") this.show(index(e)); });
    this.el.addEventListener("focusin", (e) => { this.tabStop(index(e)); this.show(index(e)); });
    this.el.addEventListener("pointerleave", () => this.hide());
    this.el.addEventListener("focusout", () => { this.tabStop(this.current); this.hide(); });
    this.el.addEventListener("scroll", () => {
      if (this.rows[this.showing]?.button.matches(":focus-visible")) this.show(this.showing);
      else this.hide();
    }, { passive: true });
  }

  update(messages: readonly Message[]): void {
    const from = this.messages.length;
    this.messages = messages;
    const before = this.rows.length;
    for (let i = from; i < messages.length; i++) {
      const m = messages[i]!;
      if (m.role !== "user") continue;
      const n = this.rows.length + 1;
      const button = h("button.turn-nav__item", {
        type: "button", tabindex: "-1", dataset: { turn: n },
        "aria-label": t("turnNav.go", { n }) + " · " + clip(m.text.slice(0, 256), 80),
      });
      this.rows.push({ start: i, button });
      this.el.appendChild(button);
    }
    if (before !== this.rows.length) {
      this.el.hidden = false;
      this.feed.classList.add("feed--turns");
      this.schedule();
    }
    if (this.showing >= 0 && this.showing === this.rows.length - 1) this.updatePreview();
  }

  clear(): void {
    if (this.frame !== null) env.win.cancelAnimationFrame(this.frame);
    this.frame = null;
    this.cancelSeek();
    this.hide();
    this.current = this.tab = -1;
    this.rows = [];
    this.messages = [];
    clear(this.el);
    this.el.hidden = true;
    this.feed.classList.remove("feed--turns");
  }

  /** Coalesce scroll and resize events. At the bottom there is no need to measure any messages. */
  schedule(): void {
    if (this.frame !== null || !this.rows.length) return;
    this.frame = env.win.requestAnimationFrame(() => {
      this.frame = null;
      const f = this.feed;
      if (!f.clientHeight || !this.rows.length) { this.hide(); return; }
      if (this.seeking >= 0) return;
      const atEnd = f.scrollHeight - f.clientHeight - f.scrollTop <= AT_BOTTOM_PX;
      const line = f.getBoundingClientRect().top + Math.min(76, f.clientHeight * 0.25);
      this.select(atEnd ? (this.atEnd >= 0 ? this.atEnd : this.rows.length - 1) : turnAt(this.rows.length, (i) => this.top(i), line));
    });
  }

  private top(i: number): number {
    const msg = this.messages[this.rows[i]!.start]!;
    return this.node(msg.id)?.getBoundingClientRect().top ?? Infinity;
  }

  private select(i: number): void {
    if (this.current === i) return;
    const old = this.rows[this.current]?.button;
    old?.removeAttribute("aria-current");
    this.current = i;
    const button = this.rows[i]!.button;
    button.setAttribute("aria-current", "true");
    if (!this.el.matches(":focus-within")) this.tabStop(i);
    if (!this.el.matches(":hover")) this.reveal(button);
  }

  private tabStop(i: number): void {
    if (i === this.tab || !this.rows[i]) return;
    const old = this.rows[this.tab]?.button;
    if (old) old.tabIndex = -1;
    this.rows[i]!.button.tabIndex = 0;
    this.tab = i;
  }

  private reveal(button: HTMLElement): void {
    const rail = this.el;
    if (button.offsetTop < rail.scrollTop || button.offsetTop + button.offsetHeight > rail.scrollTop + rail.clientHeight) {
      rail.scrollTop = button.offsetTop - (rail.clientHeight - button.offsetHeight) / 2;
    }
  }

  private destination(i: number): number {
    const f = this.feed;
    const top = f.scrollTop + this.top(i) - f.getBoundingClientRect().top - 16;
    return Math.max(0, Math.min(top, f.scrollHeight - f.clientHeight));
  }

  private go(i: number): void {
    if (!this.rows[i]) return;
    this.hide();
    const f = this.feed;
    const top = this.destination(i);
    const bottom = f.scrollHeight - f.clientHeight - top <= AT_BOTTOM_PX;
    // Release the streaming follower before the first scroll event, which arrives a frame later.
    this.follow(bottom);
    // Several short turns can share the last screen. Keep the one explicitly chosen active.
    this.atEnd = bottom ? i : -1;
    this.select(i);
    this.seeking = !bottom && Math.abs(top - f.scrollTop) > 1 && "onscrollend" in f ? i : -1;
    // An animated scroll can swallow the first wheel gesture, or fight a streaming answer.
    f.scrollTo({ top, behavior: "instant" });
  }

  cancelSeek(): void { this.seeking = this.atEnd = -1; }

  private settle(): void {
    if (this.seeking < 0) return;
    // Offscreen answers have estimated heights (content-visibility). Correct once after real layout.
    const top = this.destination(this.seeking);
    this.cancelSeek();
    if (Math.abs(this.feed.scrollTop - top) > 1) this.feed.scrollTo({ top, behavior: "instant" });
  }

  private key(e: KeyboardEvent, i: number): void {
    if (!this.rows[i]) return;
    const last = this.rows.length - 1;
    const page = Math.max(1, Math.floor(this.el.clientHeight / this.rows[i]!.button.offsetHeight));
    const targets: Record<string, number> = { ArrowUp: i - 1, ArrowDown: i + 1, Home: 0, End: last, PageUp: i - page, PageDown: i + page };
    const next = targets[e.key];
    if (next !== undefined) {
      const button = this.rows[Math.max(0, Math.min(next, last))]!.button;
      this.reveal(button);
      button.focus({ preventScroll: true });
    } else if (e.key === "Escape") this.feed.focus({ preventScroll: true });
    else return;
    e.preventDefault();
    e.stopPropagation();
  }

  private show(i: number): void {
    const row = this.rows[i];
    if (!row) return;
    if (this.showing !== i) this.hide();
    this.showing = i;
    row.button.setAttribute("aria-describedby", this.preview.id);
    const m = this.messages[row.start]!;
    this.question.textContent = m.role === "user" ? clip(m.text.slice(0, 300), 100) : "";
    this.updatePreview();
    this.preview.hidden = false;
    const r = row.button.getBoundingClientRect();
    const y = r.top + r.height / 2 - this.feed.getBoundingClientRect().top;
    this.preview.style.setProperty("--turn-y", y + "px");
  }

  private updatePreview(): void {
    const value = turnExcerpt(this.messages, this.rows[this.showing]!.start) || t("turnNav.empty");
    if (this.answer.textContent !== value) this.answer.textContent = value;
  }

  private hide(): void {
    this.rows[this.showing]?.button.removeAttribute("aria-describedby");
    this.showing = -1;
    this.preview.hidden = true;
    this.question.textContent = this.answer.textContent = "";
  }
}
