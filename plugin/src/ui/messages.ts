// The transcript's DOM. `Feed.update(state)` walks the messages, and only a message whose object changed
// (applyEvent keeps untouched ones identical) is patched; inside it only the blocks that changed.
// A streamed token therefore costs one MdView.set on the last block, whatever the length of the chat.
import type { ChipSummary } from "../types.ts";
import type { AssistantMessage, Message, NoticeMessage, TranscriptState, UserMessage } from "./transcript.ts";
import { answerText, textsOf } from "./transcript.ts";
import { linkCallouts, takeCalloutsDirty } from "./callout.ts";
import { collectSources } from "./markdown.ts";
import type { CitedSource } from "./markdown.ts";
import { dots, glint, permSeg, planSeg, steerSeg, stepsSeg, textSeg, thoughtSeg, toSegs } from "./parts.ts";
import type { Ctx, MsgActions, SegView } from "./parts.ts";
import { CHIP_ICON, clear, env, flashCheck, fmtTokens, h, icon, setKids } from "./dom.ts";
import { noteLine, savedLabel, trySave } from "./notes.ts";
import type { NoteState } from "./notes.ts";
import { Pacer, thinkOf } from "./think.ts";
import { START, intentUp, isUpKey, pinned, readingPosition, readingTop, scrolled } from "./follow.ts";
import type { FeedPosition, Follow } from "./follow.ts";
import { TurnNav, turnAt } from "./turn-nav.ts";
import { chatZoomPercent, DEFAULT_APPEARANCE } from "./appearance.ts";
import type { Think } from "./think.ts";
import { t } from "../i18n.ts";
import type { Key } from "../i18n.ts";

export type { FeedPosition, MsgActions };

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
        v = seg.kind === "text" ? textSeg(ctx) : seg.kind === "steer" ? steerSeg() : seg.kind === "thought" ? thoughtSeg() : seg.kind === "steps" ? stepsSeg() : seg.kind === "plan" ? planSeg() : permSeg();
        this.segs[i] = v;
        this.parts.appendChild(v.el);
      }
      v.update(seg, ctx);
    });
    for (const old of this.segs.splice(segs.length)) old.el.remove();
  }

  /** The Feed's working line goes under this answer, above its foot. */
  host(line: HTMLElement): void { if (line.parentNode !== this.el) this.el.insertBefore(line, this.foot); }

  private selectedText(): string {
    const root = this.parts.getRootNode() as ShadowRoot & { getSelection?(): Selection | null };
    const s = root.getSelection?.() ?? this.parts.ownerDocument.getSelection();
    if (!s || s.isCollapsed || !s.rangeCount) return "";
    // Never take text from another answer, tools, or Zotero's surrounding document.
    const range = s.getRangeAt(0);
    for (const md of this.parts.querySelectorAll(":scope > .md")) {
      if (md.contains(range.commonAncestorContainer)) return (s.toString() || range.toString()).trim();
    }
    return "";
  }

  private paintFoot(msg: AssistantMessage, f: PatchFlags): void {
    if (!msg.done) { this.foot.hidden = true; return; }
    this.foot.hidden = false;
    if (this.sourcesFor !== msg) {
      this.sourcesFor = msg;
      this.sources = collectSources(textsOf(msg));
    }
    const text = answerText(msg);
    const aside = text ? h("button.lnk.foot__aside", {
      type: "button", title: t("side.tip"), "aria-label": t("side.ask"),
      // Keep the selection while the button is being clicked.
      onmousedown: (e: MouseEvent) => { if (e.button === 0) e.preventDefault(); },
      onclick: () => this.actions.askAside(msg.id, this.selectedText()),
    }, icon("aside"), h("span", null, t("side.ask"))) : null;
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
      h("div.foot__row", null, srcBtn, h("span.foot__fill"), usage ? h("span.foot__usage", null, usage) : null, h("span.foot__acts", null, aside, copyBtn, noteBtn, explainBtn, retryBtn)),
      this.saving ? h("div.noteline.noteline--saving", { role: "status" }, t("note.organizing")) :
        this.note ? noteLine(this.note, (uri) => this.actions.open(uri)) : null,
      list);
  }

  private async saveNote(): Promise<void> {
    this.saving = true;
    this.paintFoot(this.msg, this.flags);
    this.note = await trySave(() => this.actions.saveAnswer(this.msg.id));
    this.saving = false;
    this.paintFoot(this.msg, this.flags);
    this.announce("ok" in this.note ? savedLabel(this.note.ok) : t("note.saveFailedShort"));
  }
}

// ───────────────────────────── user and notice ─────────────────────────────

function chipRow(chips: ChipSummary[], actions: MsgActions): HTMLElement {
  return h("div.ubub__chips", null, chips.map((c) =>
    h("button.chip.chip--sm", { type: "button", title: c.text ? `${c.label}: ${c.text.slice(0, 300)}` : c.label, ...(c.kind === "image" || c.kind === "file" ? { disabled: true } : { onclick: () => actions.open(c.ref) }) },
      h("span.chip__i", null, icon(CHIP_ICON[c.kind] ?? "item")), h("span.chip__t", null, c.label))));
}

function userView(m: UserMessage, actions: MsgActions): HTMLElement {
  const copy = h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("question.copy"), title: t("common.copy") }, icon("copy"));
  copy.addEventListener("click", () => { actions.copy(m.text); flashCheck(copy); });
  const revise = (mode: "edit" | "undo", label: string) => h("button.iconbtn.iconbtn--sm.uactions__" + mode, {
    type: "button", title: label, "aria-label": label, onclick: () => actions.revise(m.id, mode),
  }, icon(mode === "edit" ? "pencil" : "undo"));
  return h("div.msg.msg--user", null,
    h("div.ubub", null, m.chips.length ? chipRow(m.chips, actions) : null, h("p.ubub__text", null, m.text)),
    h("div.uactions", null, copy, revise("edit", t("question.edit")), revise("undo", t("question.undo"))));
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
  private zoom = DEFAULT_APPEARANCE.chatZoom;
  private zoomBadge: HTMLElement;
  private zoomTimer?: number;
  private saveZoom: (percent: number) => void;
  private turns: TurnNav;
  private live: HTMLElement;
  private views = new Map<string, { msg: Message; el: HTMLElement; asst?: AssistantView }>();
  /** Whether new content scrolls the feed (follow.ts): only until the reader moves up. */
  private follow: Follow = START;
  private savedPosition?: FeedPosition;
  private restoring?: FeedPosition;
  private restoreFrame: number | null = null;
  private readingBlock?: Element;
  private empty: HTMLElement | null = null;
  private lastState: TranscriptState | null = null;
  private lastRetry = false;
  private opts = { showThinking: true, expandTools: false, showUsage: false };

  private actions: MsgActions;

  constructor(actions: MsgActions, saveZoom: (percent: number) => void) {
    this.actions = actions;
    this.saveZoom = saveZoom;
    this.inner = h("div.feed__inner");
    this.scroller = h("div.feed", { tabindex: "0", role: "log", "aria-label": t("feed.label"), "aria-live": "off" }, this.inner);
    this.jump = h("button.jump", { type: "button", hidden: true, "aria-label": t("feed.jump"), title: t("feed.jumpTip"), onclick: () => this.toBottom(true) }, icon("down"));
    this.live = h("div.sr", { role: "status", "aria-live": "polite" });
    this.turns = new TurnNav(this.scroller, (id) => this.views.get(id)?.el, (bottom) => {
      this.releasePosition();
      this.take({ ...pinned(this.scroller), on: bottom });
    });
    const reset = `${t("common.default")} (100%) · Ctrl+0`;
    this.zoomBadge = h("button.feed-zoom", { type: "button", hidden: true, title: reset, "aria-label": reset, onclick: () => this.resetZoom() });
    this.el = h("div.feedwrap", null, this.scroller, this.turns.el, this.turns.preview, this.jump, this.live, this.zoomBadge);
    // Intercept before the reading-position and follow handlers see a scroll.
    let fineAt = -Infinity, fineDirection = 0;
    this.el.addEventListener("wheel", (e) => {
      if (!e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || !e.deltaY || !this.views.size) return;
      const path = e.composedPath();
      if (!path.includes(this.scroller) && !path.includes(this.zoomBadge)) return;
      e.preventDefault();
      e.stopPropagation();
      const direction = -Math.sign(e.deltaY);
      // High-resolution trackpads can send dozens of tiny deltas per notch.
      if (e.deltaMode === 0 && Math.abs(e.deltaY) < 40) {
        if (direction === fineDirection && e.timeStamp - fineAt < 100) return;
        fineAt = e.timeStamp;
        fineDirection = direction;
      }
      this.changeZoom(this.zoom + 10 * direction);
    }, { capture: true, passive: false });
    this.scroller.addEventListener("scroll", () => {
      const s = this.scroller;
      if (!s.clientHeight) return;
      // Native scroll anchoring may run before ResizeObserver. Don't treat that as a reader's scroll.
      if (this.restoring && (this.restoreFrame !== null || s.scrollHeight !== this.follow.height)) {
        this.alignPosition();
        return;
      }
      if (Math.abs(s.scrollTop - this.follow.top) > 0.5) this.releasePosition();
      this.take(scrolled(this.follow, s));
    });
    for (const event of ["pointerdown", "wheel", "touchstart", "keydown"]) {
      this.scroller.addEventListener(event, () => this.releasePosition(), { passive: true });
    }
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
      let gutter = 0;
      const ro = new RO(() => {
        if (!this.scroller.clientHeight) return;
        // The composer sits outside the transcript's native scrollbar.
        const width = this.scroller.offsetWidth - this.scroller.clientWidth;
        if (width !== gutter) {
          gutter = width;
          this.el.closest<HTMLElement>(".chat")?.style.setProperty("--chat-gutter", width + "px");
        }
        if (this.restoring) this.alignPosition();
        else if (this.follow.on) this.toBottom(false);
        this.turns.schedule();
      });
      ro.observe(this.inner);
      ro.observe(this.scroller); // the feed itself shrinking (the composer grew)
    }
  }

  setZoom(percent: number): void {
    if (percent === this.zoom) return;
    const position = this.views.size && this.scroller.clientHeight ? this.capturePosition() : null;
    this.zoom = percent;
    this.el.closest<HTMLElement>(".chat")?.style.setProperty("--chat-zoom", String(percent / 100));
    if (position) this.restorePosition(position);
  }

  resetZoom(): void { this.changeZoom(DEFAULT_APPEARANCE.chatZoom); }

  private changeZoom(value: number): void {
    const percent = chatZoomPercent(value);
    if (percent !== this.zoom) {
      this.setZoom(percent);
      this.saveZoom(percent);
    }
    setKids(this.zoomBadge, h("span", null, `${percent}%`), icon("undo"));
    this.zoomBadge.hidden = false;
    env.win.clearTimeout(this.zoomTimer);
    this.zoomTimer = env.win.setTimeout(() => { this.zoomBadge.hidden = true; }, 1800);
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

  /** Capture before hiding the chat. A second call from the history view keeps the visible snapshot. */
  capturePosition(): FeedPosition {
    const s = this.scroller;
    if (this.restoring && (this.restoreFrame !== null || s.scrollTop === this.follow.top)) return this.restoring;
    const p = readingPosition(this.follow, s, this.savedPosition);
    const msgs = this.lastState?.messages;
    if (s.clientHeight && !p.bottom && msgs?.length) {
      // offsetTop ignores the message's entrance animation. The scroller and rows share .feedwrap.
      const row = (i: number) => this.views.get(msgs[i]!.id)!.el;
      const top = (i: number) => row(i).offsetTop - s.offsetTop;
      const line = p.top + Math.min(24, s.clientHeight / 4);
      const i = turnAt(msgs.length, top, line);
      const el = row(i);
      const y = top(i);
      p.anchor = { id: msgs[i]!.id, offset: y - p.top };
      // An image or a diagram may change height within a long answer, above the paragraph being read.
      const blocks = el.querySelectorAll(".parts > .md > *");
      if (blocks.length) {
        const origin = el.getBoundingClientRect().top;
        const blockTop = (j: number) => y + blocks[j]!.getBoundingClientRect().top - origin;
        const j = turnAt(blocks.length, blockTop, line);
        const blockY = blockTop(j);
        if (blockY <= line) p.anchor.block = { index: j, offset: blockY - p.top };
      }
    }
    return this.savedPosition = p;
  }

  /** Call after rendering the new transcript. ResizeObserver also handles a still-hidden history view. */
  restorePosition(p: FeedPosition = { bottom: true, top: 0 }): void {
    this.releasePosition();
    this.turns.cancelSeek();
    this.savedPosition = this.restoring = p;
    this.take({ ...this.follow, on: false });
    if (this.scroller.clientHeight) this.alignPosition();
    else {
      // Hiding and reopening within one frame can leave both observed sizes unchanged.
      this.restoreFrame = env.win.requestAnimationFrame(() => {
        this.restoreFrame = null;
        this.alignPosition();
      });
    }
  }

  private alignPosition(): void {
    const p = this.restoring, s = this.scroller;
    if (!p || !s.clientHeight) return;
    if (p.bottom) { this.toBottom(false); return; }
    const el = p.anchor && this.views.get(p.anchor.id)?.el;
    const y = el && el.offsetTop - s.offsetTop;
    let blockTop: number | undefined;
    if (p.anchor?.block && el && y != null) {
      if (!this.readingBlock || !el.contains(this.readingBlock)) {
        this.readingBlock = el.querySelectorAll(".parts > .md > *")[p.anchor.block.index];
      }
      if (this.readingBlock) blockTop = y + this.readingBlock.getBoundingClientRect().top - el.getBoundingClientRect().top;
    }
    const target = readingTop(p, s, y, blockTop);
    if (Math.abs(s.scrollTop - target) > 0.5) s.scrollTop = target;
    this.take({ ...pinned(s), on: false });
    this.turns.schedule();
  }

  private releasePosition(): void {
    if (this.restoreFrame !== null) env.win.cancelAnimationFrame(this.restoreFrame);
    this.restoreFrame = null;
    this.readingBlock = undefined;
    this.savedPosition = this.restoring = undefined;
  }

  toBottom(smooth: boolean): void {
    this.releasePosition();
    this.turns.cancelSeek();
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
    this.turns.update(msgs);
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

  private reset(): void {
    this.releasePosition();
    this.turns.clear();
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

  clear(): void { this.reset(); this.lastState = null; clear(this.live); this.syncEmpty(); }
}
