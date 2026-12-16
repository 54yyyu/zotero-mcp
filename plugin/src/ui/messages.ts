// The transcript's DOM. `Feed.update(state)` walks the messages, and only a message whose object changed
// (applyEvent keeps untouched ones identical) is patched; inside it only the blocks that changed.
// A streamed token therefore costs one MdView.set on the last block, whatever the length of the chat.
import type { ChipSummary } from "../types.ts";
import type { AssistantMessage, Message, NoticeMessage, TranscriptState, UserMessage } from "./transcript.ts";
import { answerText, textsOf } from "./transcript.ts";
import { linkCallouts, takeCalloutsDirty } from "./callout.ts";
import { collectSources } from "./markdown.ts";
import type { CitedSource } from "./markdown.ts";
import { dots, glint, permSeg, planSeg, stepsSeg, textSeg, thoughtSeg, toSegs } from "./parts.ts";
import type { Ctx, MsgActions, SegView } from "./parts.ts";
import { CHIP_ICON, clear, env, flashCheck, fmtTokens, h, icon, setKids } from "./dom.ts";
import { noteLine, trySave } from "./notes.ts";
import type { NoteState } from "./notes.ts";
import { Pacer, thinkOf } from "./think.ts";
import { START, intentUp, isUpKey, pinned, scrolled } from "./follow.ts";
import type { Follow } from "./follow.ts";
import type { Think } from "./think.ts";
import { t } from "../i18n.ts";
import type { Key } from "../i18n.ts";

export type { MsgActions };

interface PatchFlags { live: boolean; canRetry: boolean; showThinking: boolean; expandTools: boolean; showUsage: boolean }

// ───────────────────────────── the working line ─────────────────────────────

/** The one working line (the Feed has one): the dot matrix, whose pattern is `data-s`, and the glinting label
 * (styles-think.ts). It sits under the running answer, or under the last message while the agent starts. */
class WorkLine {
  readonly el: HTMLElement;
  private t = h("span.working__t.glint");
  constructor() { this.el = h("div.working", { role: "status" }, dots(), this.t); }
  show(t: Think): void { this.el.dataset.s = t.state; glint(this.t, t.label); }
}

const CLOCK = { now: () => Date.now(), set: (fn: () => void, ms: number) => env.win.setTimeout(fn, ms), clear: (t: unknown) => env.win.clearTimeout(t as number) };

// ───────────────────────────── assistant message ─────────────────────────────

const STOP_NOTE: Record<string, Key> = { cancelled: "stop.cancelled", max_tokens: "stop.maxTokens", refusal: "stop.refusal" };

class AssistantView {
  readonly el: HTMLElement;
  private parts = h("div.parts");
  private foot = h("div.foot", { hidden: true });
  private segs: SegView[] = [];
  private sourcesOpen = false;
  private sourcesFor: AssistantMessage | null = null;
  private sources: CitedSource[] = [];
  private note: NoteState | null = null;
  private saving = false;
  private msg!: AssistantMessage;
  private flags: PatchFlags = { live: false, canRetry: false, showThinking: true, expandTools: false, showUsage: false };

  /** A thought is streaming and shown: its row carries the indicator (parts.ts thoughtSeg), so the working line hides. */
  get thinkingInRow(): boolean { return this.flags.live && this.flags.showThinking && this.msg.blocks.at(-1)?.type === "thought"; }

  private actions: MsgActions;
  private announce: (s: string) => void;

  constructor(actions: MsgActions, announce: (s: string) => void) {
    this.actions = actions;
    this.announce = announce;
    this.el = h("div.msg.msg--assistant", { role: "article" }, this.parts, this.foot);
  }

  patch(msg: AssistantMessage, flags: PatchFlags): void {
    const sameMsg = this.msg === msg;
    const f = this.flags;
    const sameOpts = f.showThinking === flags.showThinking && f.expandTools === flags.expandTools && f.showUsage === flags.showUsage;
    if (sameMsg && sameOpts && f.live === flags.live && f.canRetry === flags.canRetry) return;
    this.msg = msg; this.flags = flags;
    this.el.dataset.state = msg.done ? msg.stop ?? "end_turn" : "running";
    const ctx: Ctx = { msg, live: flags.live && !msg.done, expandTools: flags.expandTools, actions: this.actions, announce: this.announce };
    if (!sameMsg || !sameOpts) this.patchParts(msg, ctx);
    this.paintFoot(msg, flags);
  }

  private patchParts(msg: AssistantMessage, ctx: Ctx): void {
    const segs = toSegs(msg.blocks, this.flags.showThinking);
    segs.forEach((seg, i) => {
      let v = this.segs[i];
      if (v && v.kind !== seg.kind) { // a different kind at this position: replace it and everything after
        for (const old of this.segs.splice(i)) old.el.remove();
        v = undefined;
      }
      if (!v) {
        v = seg.kind === "text" ? textSeg(ctx) : seg.kind === "thought" ? thoughtSeg() : seg.kind === "steps" ? stepsSeg() : seg.kind === "plan" ? planSeg() : permSeg();
        this.segs[i] = v;
        this.parts.appendChild(v.el);
      }
      v.update(seg, ctx);
    });
    for (const old of this.segs.splice(segs.length)) old.el.remove();
  }

  /** The Feed's working line goes under this answer, above its foot. */
  host(line: HTMLElement): void { if (line.parentNode !== this.el) this.el.insertBefore(line, this.foot); }

  private paintFoot(msg: AssistantMessage, f: PatchFlags): void {
    if (!msg.done) { this.foot.hidden = true; return; }
    this.foot.hidden = false;
    if (this.sourcesFor !== msg) {
      this.sourcesFor = msg;
      this.sources = collectSources(textsOf(msg));
    }
    const text = answerText(msg);
    const copyBtn = h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("answer.copy"), title: t("common.copy"), disabled: text ? null : true }, icon("copy"));
    copyBtn.addEventListener("click", () => { this.actions.copy(text); flashCheck(copyBtn); });
    const noteBtn = h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("answer.saveNoteLabel"), title: t("answer.saveNote"), disabled: text && !this.saving ? null : true, onclick: () => void this.saveNote() }, icon("note"));
    // The last answer only: asking again is about what was just said.
    const explainBtn = f.canRetry && text
      ? h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("answer.explainLabel"), title: t("answer.explainTip"), onclick: () => this.actions.explain() }, icon("bulb"))
      : null;
    const retryBtn = f.canRetry
      ? h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("common.tryAgain"), title: t("common.tryAgain"), onclick: () => this.actions.retry(msg.id) }, icon("retry"))
      : null;
    const u = msg.usage;
    // Tokens and cost are off by default: a running price under every answer makes people hesitate to ask.
    const usage = f.showUsage && u && (u.inputTokens || u.outputTokens || u.costUsd)
      ? [u.inputTokens ? t("usage.in", { n: fmtTokens(u.inputTokens) }) : "", u.outputTokens ? t("usage.out", { n: fmtTokens(u.outputTokens) }) : "", u.costUsd ? `$${u.costUsd.toFixed(u.costUsd < 0.1 ? 3 : 2)}` : ""].filter(Boolean).join(" · ")
      : "";
    const n = this.sources.length;
    const srcBtn = n
      ? h("button.foot__src", { type: "button", "aria-expanded": String(this.sourcesOpen), onclick: () => { this.sourcesOpen = !this.sourcesOpen; this.paintFoot(msg, f); } },
        icon("chev", "foot__chev"), t("answer.sources", { n }))
      : null;
    const list = n && this.sourcesOpen
      ? h("ul.sources", null, this.sources.map((s) => h("li", null,
        h("button.source", { type: "button", onclick: () => this.actions.open(s.href), title: s.href.replace(/^zotero:\/\//, "") },
          icon("item"), h("span.source__t", null, s.label),
          s.pages.length ? h("span.source__p", null, t(s.pages.length === 1 ? "answer.page" : "answer.pages", { pages: s.pages.join(", ") })) : null))))
      : null;
    const stop = STOP_NOTE[msg.stop ?? "end_turn"];
    const note = stop ? t(stop) : "";
    this.foot.className = `foot${this.sourcesOpen ? " foot--open" : ""}`;
    setKids(this.foot,
      note ? h(`div.stopnote.stopnote--${msg.stop}`, null, icon(msg.stop === "cancelled" ? "stop" : "warn"), note) : null,
      h("div.foot__row", null, srcBtn, h("span.foot__fill"), usage ? h("span.foot__usage", null, usage) : null, h("span.foot__acts", null, copyBtn, noteBtn, explainBtn, retryBtn)),
      this.note ? noteLine(this.note, (uri) => this.actions.open(uri)) : null,
      list);
  }

  private async saveNote(): Promise<void> {
    this.saving = true;
    this.paintFoot(this.msg, this.flags);
    this.note = await trySave(() => this.actions.saveAnswer(this.msg.id));
    this.saving = false;
    this.paintFoot(this.msg, this.flags);
    this.announce("ok" in this.note ? t("note.saved") : t("note.saveFailedShort"));
  }
}

// ───────────────────────────── user and notice ─────────────────────────────

function chipRow(chips: ChipSummary[], actions: MsgActions): HTMLElement {
  return h("div.ubub__chips", null, chips.map((c) =>
    h(c.ref.libraryID ? "button.chip.chip--sm" : "span.chip.chip--sm", {
      title: c.text ? `${c.label}: ${c.text.slice(0, 300)}` : c.label,
      ...(c.ref.libraryID ? { type: "button", onclick: () => actions.open(c.ref) } : {}),
    },
      h("span.chip__i", null, icon(CHIP_ICON[c.kind] ?? "item")), h("span.chip__t", null, c.label))));
}

function userView(m: UserMessage, actions: MsgActions): HTMLElement {
  return h("div.msg.msg--user", null,
    h("div.ubub", null, m.chips.length ? chipRow(m.chips, actions) : null, h("p.ubub__text", null, m.text)));
}

function noticeView(m: NoticeMessage, actions: MsgActions): HTMLElement {
  const bad = m.level !== "info";
  return h(`div.msg.notice.notice--${m.level}`, { role: m.level === "error" ? "alert" : "status" },
    h("span.notice__i", null, icon(m.level === "info" ? "info" : "warn")),
    h("div.notice__body", null,
      h("div.notice__msg", null, m.message),
      m.hint ? h("div.notice__hint", null, m.hint) : null,
      bad ? h("div.notice__acts", null, h("button.btn.btn--sm", { type: "button", onclick: () => actions.checkSetup() }, t("common.checkSetup"))) : null));
}

// ───────────────────────────── the feed ─────────────────────────────

export class Feed {
  readonly el: HTMLElement;
  private scroller: HTMLElement;
  private inner: HTMLElement;
  private line = new WorkLine();
  private pace = new Pacer((t) => this.line.show(t), CLOCK);
  private pending: string | null = null;
  private jump: HTMLElement;
  private live: HTMLElement;
  private views = new Map<string, { msg: Message; el: HTMLElement; asst?: AssistantView }>();
  /** Whether new content scrolls the feed (follow.ts): only until the reader moves up. */
  private follow: Follow = START;
  private empty: HTMLElement | null = null;
  private lastState: TranscriptState | null = null;
  private lastRetry = false;
  private opts = { showThinking: true, expandTools: false, showUsage: false };

  private actions: MsgActions;

  constructor(actions: MsgActions) {
    this.actions = actions;
    this.inner = h("div.feed__inner");
    this.scroller = h("div.feed", { tabindex: "0", role: "log", "aria-label": t("feed.label"), "aria-live": "off" }, this.inner);
    this.jump = h("button.jump", { type: "button", hidden: true, "aria-label": t("feed.jump"), title: t("feed.jumpTip"), onclick: () => this.toBottom(true) }, icon("down"));
    this.live = h("div.sr", { role: "status", "aria-live": "polite" });
    this.el = h("div.feedwrap", null, this.scroller, this.jump, this.live);
    this.inner.addEventListener("contextmenu", (e) => this.selectionMenu(e));
    this.scroller.addEventListener("scroll", () => this.take(scrolled(this.follow, this.scroller)));
    // The scroll event comes a frame late, and a token rendered in that gap would snap a reader back down. Intent to read
    // upward (wheel up, PageUp, Home, arrow up, a finger dragging down) lets go of the bottom at once; only coming back
    // down to the bottom (or the jump button) takes it again — never a band near the bottom, which trapped a trackpad.
    const letGo = () => this.take(intentUp(this.follow, this.scroller));
    this.scroller.addEventListener("wheel", (e) => { if (e.deltaY < 0) letGo(); }, { passive: true });
    this.scroller.addEventListener("keydown", (e) => { if (isUpKey(e)) letGo(); });
    let touchY: number | null = null;
    this.scroller.addEventListener("touchstart", (e) => { touchY = e.touches[0]?.clientY ?? null; }, { passive: true });
    this.scroller.addEventListener("touchmove", (e) => {
      const y = e.touches[0]?.clientY;
      if (y != null && touchY != null && y > touchY + 2) letGo();
      if (y != null) touchY = y;
    }, { passive: true });
    const RO = env.win.ResizeObserver;
    if (RO) {
      const ro = new RO(() => { if (this.follow.on) this.toBottom(false); });
      ro.observe(this.inner);
      ro.observe(this.scroller); // the feed itself shrinking (the composer grew)
    }
  }

  /** Content shown when the transcript is empty (the empty state); removed as soon as a message exists. */
  setEmpty(node: HTMLElement | null): void {
    if (this.empty && this.empty !== node) this.empty.remove();
    this.empty = node;
    this.syncEmpty();
  }
  private syncEmpty(): void {
    const has = this.views.size > 0;
    if (this.empty) {
      if (!has && this.empty.parentNode !== this.inner) this.inner.insertBefore(this.empty, this.inner.firstChild);
      if (has && this.empty.parentNode === this.inner) this.empty.remove();
    }
    this.inner.classList.toggle("feed__inner--empty", !has && !!this.empty);
  }

  announce(s: string): void { this.live.textContent = s; }

  /** What the working line says before the turn runs ("Starting Claude Code", "Sending"); null: nothing is starting. */
  setPending(label: string | null): void {
    this.pending = label;
    this.syncLine();
    if (label !== null && this.follow.on) this.toBottom(false);
  }

  /** The one indicator: under the running answer (hidden while that answer's thought row carries it), else under the last
   * message while something starts, else nowhere (no timer, no animation). */
  private syncLine(): void {
    const el = this.line.el;
    const run = this.lastState?.running ? this.views.get(this.lastState.running) : undefined;
    if (run?.asst && run.msg.role === "assistant" && !run.msg.done) {
      const started = el.classList.contains("working--pending");
      run.asst.host(el);
      el.classList.remove("working--pending");
      el.hidden = run.asst.thinkingInRow;
      if (started) this.pace.jump(thinkOf(run.msg.blocks)); else this.pace.push(thinkOf(run.msg.blocks));
    } else if (this.pending !== null) {
      if (el.parentNode !== this.inner || el.nextSibling) this.inner.appendChild(el);
      el.classList.add("working--pending");
      el.hidden = false;
      this.pace.push({ state: "thinking", label: this.pending });
    } else {
      el.remove();
      this.pace.drop();
    }
  }

  toBottom(smooth: boolean): void {
    const s = this.scroller;
    const reduce = env.win.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (smooth && !reduce) s.scrollTo({ top: s.scrollHeight, behavior: "smooth" });
    else s.scrollTop = s.scrollHeight;
    this.take(pinned(s));
  }

  private take(f: Follow): void {
    this.follow = f;
    this.jump.hidden = f.on;
  }

  /** Re-render after the state changed. `canRetry`: the last answer may offer "Try again". */
  update(state: TranscriptState, canRetry: boolean): void {
    this.lastState = state;
    this.lastRetry = canRetry;
    const msgs = state.messages;
    // A different conversation (new chat, resumed one): rebuild.
    if (this.views.size && (msgs[0]?.id !== this.views.keys().next().value || msgs.length < this.views.size)) this.reset();
    const lastAsst = msgs.findLastIndex((m) => m.role === "assistant");

    msgs.forEach((m, i) => {
      let v = this.views.get(m.id);
      if (!v) {
        v = this.create(m);
        this.views.set(m.id, v);
        this.inner.insertBefore(v.el, this.line.el.parentNode === this.inner ? this.line.el : null);
      }
      if (v.asst && m.role === "assistant") v.asst.patch(m, { live: state.running === m.id, canRetry: canRetry && i === lastAsst && m.done, ...this.opts });
      else if (v.msg !== m) {
        const fresh = this.create(m).el;
        v.el.replaceWith(fresh);
        v.el = fresh;
      }
      v.msg = m;
    });
    this.syncLine();
    this.syncEmpty();
    if (takeCalloutsDirty()) linkCallouts(this.inner);
    if (this.follow.on) this.toBottom(false);
  }

  private create(m: Message): { msg: Message; el: HTMLElement; asst?: AssistantView } {
    if (m.role === "assistant") {
      const asst = new AssistantView(this.actions, (s) => this.announce(s));
      return { msg: m, el: asst.el, asst };
    }
    return { msg: m, el: m.role === "user" ? userView(m, this.actions) : noticeView(m, this.actions) };
  }

  private selectionMenu(e: MouseEvent): void {
    const target = (e.target as Element).closest(".ubub__text, .msg--assistant .md");
    if (!target) return;
    // Chromium scopes selections to the shadow root. Gecko exposes them on the window.
    const root = this.el.getRootNode() as ShadowRoot & { getSelection?(): Selection | null };
    const selection = root.getSelection?.() ?? env.win.getSelection();
    if (!selection || selection.isCollapsed || !this.inner.contains(selection.anchorNode)
        || !this.inner.contains(selection.focusNode) || !selection.containsNode(target, true)) return;
    // Gecko can return an empty string under a non-selectable host even when the range is highlighted.
    const text = (selection.toString() || selection.getRangeAt(0).toString()).trim();
    if (!text) return;
    e.preventDefault();
    e.stopPropagation();

    // Capture the text before moving focus, which can clear the selection.
    const close = () => {
      menu.removeEventListener("focusout", onBlur);
      menu.remove();
    };
    const onBlur = (event: FocusEvent) => { if (!menu.contains(event.relatedTarget as Node | null)) close(); };
    const add = h("button.menu__item", { type: "button", onclick: () => {
      close();
      this.actions.quote(text);
    } }, t("feed.addToConversation"));
    const copy = h("button.menu__item", { type: "button", onclick: () => {
      close();
      this.actions.copy(text);
    } }, t("common.copy"));
    const menu = h("div.menu.selection-menu", {
      onmousedown: (event: MouseEvent) => event.preventDefault(),
      onkeydown: (event: KeyboardEvent) => {
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          close();
          this.scroller.focus();
        }
      },
    }, add, copy);
    menu.addEventListener("focusout", onBlur);
    this.el.append(menu);
    const bounds = this.el.getBoundingClientRect();
    menu.style.left = Math.max(0, Math.min(e.clientX - bounds.left, bounds.width - menu.offsetWidth)) + "px";
    menu.style.top = Math.max(0, Math.min(e.clientY - bounds.top, bounds.height - menu.offsetHeight)) + "px";
    add.focus({ preventScroll: true });
  }

  private reset(): void {
    this.views.clear();
    for (const k of [...this.inner.children]) if (k !== this.empty) k.remove();
    this.line.el.remove();
    this.pace.drop();
    this.follow = START;
  }

  /** The chat settings that change how messages look; applied to what is already shown too. */
  setOptions(o: { showThinking: boolean; expandTools: boolean; showUsage: boolean }): void {
    if (o.showThinking === this.opts.showThinking && o.expandTools === this.opts.expandTools && o.showUsage === this.opts.showUsage) return;
    this.opts = o;
    if (this.lastState) this.update(this.lastState, this.lastRetry);
  }

  clear(): void { this.reset(); clear(this.live); this.syncEmpty(); }
}
