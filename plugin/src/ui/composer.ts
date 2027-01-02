// The composer: context chips, the textarea, `@` and `+` search, the `/` menu, the pickers, Send / Stop.
// It owns the draft and the popups; the controller (index.ts) owns what a send does.
import type { BackendId, ContextChip, Dictation, ItemHit, PanelHost, ZoteroRef } from "../types.ts";
import { CHIP_ICON, append, env, errMessage, h, icon, isMac, setKids } from "./dom.ts";
import type { Fill } from "./economy.ts";
import { SearchPopup } from "./search.ts";
import { Pickers } from "./pickers.ts";
import type { Choices, PickKind } from "./pickers.ts";
import { ContextRing, FULL_AT } from "./ring.ts";
import type { RingInfo } from "./ring.ts";
import { SlashMenu } from "./slash.ts";
import type { SlashItem } from "./slash.ts";
import { t } from "../i18n.ts";

export type { Choices, SlashItem };

export interface ComposerOpts {
  dictate?: PanelHost["dictate"];
  search(query: string): Promise<ItemHit[]>;
  chipFor(hit: ItemHit): Promise<ContextChip>;
  open(target: string | ZoteroRef): void;
  onSend(text: string): void;
  onSteer?(text: string): void;
  onStop(): void;
  onAddChip(chip: ContextChip): void;
  onRemoveChip(chip: ContextChip): void;
  onTogglePin(chip: ContextChip): void;
  /** Something was dropped on the composer; resolves with how many chips it added. */
  onDrop(data: DataTransfer): Promise<number>;
  /** The + picker (no arguments) or a paste with file data. */
  onFiles(files?: File[]): void;
  dismissFileError(): void;
  onPick(kind: PickKind, id: string): void;
  /** The agent's models and modes. May start the agent, so it is asked only when a picker opens. */
  loadChoices(): Promise<Choices>;
  /** New chats use another agent; a chat with messages is replaced by a new one (the picker asked first). */
  switchAgent(id: BackendId): Promise<void>;
  hasMessages(): boolean;
  /** The composer got focus for the first time: a good moment to warm the agent up. */
  onFirstFocus(): void;
  checkSetup(): void;
  /** The long-chat suggestion's and the context popover's button: a new chat that carries nothing over. */
  onNewChat(): void;
  /** What the context popover lists about this chat. */
  contextInfo(): RingInfo;
  /** The context popover's Summarise now. */
  onCompact(): void;
  /** What the `/` menu lists, read each time it opens. */
  slashItems(): Promise<SlashItem[]>;
}

const B64 = /^[A-Za-z0-9+/]+={0,2}$/;

// ───────────────────────────── the composer ─────────────────────────────

export class Composer {
  readonly el: HTMLElement;
  readonly ta: HTMLTextAreaElement;
  private chipsEl = h("div.cchips", { hidden: true });
  private fileStatus = h("div.file-status", { role: "status", hidden: true });
  private hasFile = false;
  private sendBtn: HTMLButtonElement;
  private steerBtn: HTMLButtonElement;
  private mic?: HTMLButtonElement;
  private recording?: Dictation;
  private voiceStatus = h("div.voice-status", { role: "status", hidden: true });
  private draftVersion = 0;
  private plusBtn: HTMLButtonElement;
  private pop: SearchPopup;
  private pickers: Pickers;
  private enterToSend = true;
  private busy = false;
  private steerable = false;
  private steering = false;
  private blocked: string | null = null;
  private atStart = -1;
  private warmed = false;
  private ring: ContextRing;
  private longNote: HTMLElement;
  private noteDismissed = false;
  private slash: SlashMenu;

  private opts: ComposerOpts;

  constructor(opts: ComposerOpts) {
    this.opts = opts;
    this.ta = h("textarea.cin", {
      rows: "1", placeholder: t("composer.placeholder"), "aria-label": t("composer.message"), "aria-autocomplete": "list",
      oninput: () => this.onInput(),
      onkeydown: (e: KeyboardEvent) => this.onKey(e),
      onpaste: (e: ClipboardEvent) => {
        const files = Array.from(e.clipboardData?.files ?? []);
        if (files.length) { e.preventDefault(); this.opts.onFiles(files); }
      },
      onfocus: () => { if (!this.warmed) { this.warmed = true; this.opts.onFirstFocus(); } },
    }) as HTMLTextAreaElement;
    this.pop = new SearchPopup(opts, (hit) => this.pickHit(hit), () => this.afterPopClose());
    const active = (id: string | null) => { if (id) this.ta.setAttribute("aria-activedescendant", id); else this.ta.removeAttribute("aria-activedescendant"); };
    this.pop.onActive = active;

    this.plusBtn = h("button.iconbtn.iconbtn--sm", { type: "button", "aria-label": t("composer.add"), title: t("composer.addTip"), "aria-haspopup": "listbox", onclick: () => this.togglePlus() }, icon("plus")) as HTMLButtonElement;
    this.el = h("div.composer");
    this.slash = new SlashMenu(this.el, () => opts.slashItems(), (it) => this.pickSlash(it));
    this.slash.onActive = active;
    this.pickers = new Pickers(this.el, { load: () => opts.loadChoices(), pick: (k, id) => opts.onPick(k, id), switchAgent: (id) => opts.switchAgent(id), hasMessages: () => opts.hasMessages(), checkSetup: () => opts.checkSetup() });
    this.sendBtn = h("button.send", { type: "button", onclick: () => this.busy ? opts.onStop() : this.send() }, icon("send")) as HTMLButtonElement;
    const steer = t("chat.steerLabel");
    this.steerBtn = h("button.btn.btn--sm.btn--solid.send--steer", {
      type: "button", "aria-label": steer, title: steer, onclick: () => { if (this.busy) { this.ta.focus(); this.send(); } },
    }, steer) as HTMLButtonElement;

    this.ring = new ContextRing(this.el, { info: () => opts.contextInfo(), newChat: () => opts.onNewChat(), compact: () => opts.onCompact(), opening: () => { this.pickers.close(); this.pop.close(); } });
    this.longNote = h("div.cnote", { hidden: true, role: "status" },
      h("span.cnote__t", null, t("composer.long")),
      h("button.lnk", { type: "button", onclick: () => opts.onNewChat() }, icon("plus"), t("common.newChat")),
      h("button.chip__btn", { type: "button", "aria-label": t("common.dismiss"), title: t("common.dismiss"), onclick: () => { this.noteDismissed = true; this.longNote.hidden = true; } }, icon("close")));

    const b = this.pickers.buttons;
    if (opts.dictate) this.mic = h("button.iconbtn.iconbtn--sm.mic", {
      type: "button", "aria-pressed": "false", title: t("voice.start"), "aria-label": t("voice.start"),
      onclick: () => this.toggleDictation(),
    }, icon("mic")) as HTMLButtonElement;
    append(this.el, [this.pop.el, this.longNote, this.voiceStatus, this.fileStatus, this.chipsEl, this.ta,
      h("div.ctools", null, this.plusBtn, b.model, h("span.ctools__fill"), this.ring.el, b.mode, this.mic, this.steerBtn, this.sendBtn)]);
    this.wireDrop();
    env.doc.addEventListener("pointerdown", this.outside, true);
    this.syncSend();
  }

  /** The whole card is the drop target. The overlay is absolute, so nothing shifts while dragging. */
  private wireDrop(): void {
    this.el.appendChild(h("div.dropveil", { "aria-hidden": "true" }, icon("plus"), t("composer.drop")));
    let depth = 0;
    const off = () => { depth = 0; this.el.classList.remove("composer--drop"); };
    this.el.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; this.el.classList.add("composer--drop"); });
    this.el.addEventListener("dragover", (e) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "copy"; });
    this.el.addEventListener("dragleave", () => { if (--depth <= 0) off(); });
    this.el.addEventListener("drop", (e) => {
      e.preventDefault();
      off();
      if (e.dataTransfer) void this.opts.onDrop(e.dataTransfer).then((n) => { if (n) this.ta.focus(); });
    });
  }

  dispose(): void { this.draftVersion++; this.stopDictation(); env.doc.removeEventListener("pointerdown", this.outside, true); }

  private voice(message: string, finishing = false): void {
    this.voiceStatus.hidden = !message;
    this.voiceStatus.textContent = message;
    const mic = this.mic;
    if (!mic) return;
    mic.disabled = finishing;
    mic.setAttribute("aria-pressed", String(!!this.recording));
    mic.title = t(this.recording ? "voice.stop" : "voice.start");
    mic.setAttribute("aria-label", mic.title);
    mic.replaceChildren(icon(this.recording ? "stop" : "mic"));
    this.syncSend();
  }

  private toggleDictation(): void {
    if (!this.opts.dictate) return;
    this.ta.focus();
    if (this.recording) {
      // Wait for the final recognition result before enabling Send.
      this.voice(t("voice.finishing"), true);
      this.recording.stop();
      return;
    }
    let heard = false;
    const run = this.opts.dictate(
      () => { if (this.recording === run) this.voice(t("voice.listening")); },
      (phrase) => {
        if (this.recording !== run) return;
        heard = true;
        this.ta.setRangeText(phrase, this.ta.selectionStart, this.ta.selectionEnd, "end");
        this.autosize();
      });
    this.recording = run;
    this.voice(t("voice.starting"));
    const finish = (message: string) => {
      if (this.recording !== run) return;
      this.recording = undefined;
      this.voice(message);
    };
    void run.done.then(() => finish(heard ? "" : t("voice.empty")), () => finish(t("voice.error")));
  }

  /** Discard late results if the user changes chat or closes the panel. */
  stopDictation(): void {
    this.recording?.stop();
    this.recording = undefined;
    if (!this.voiceStatus.hidden) this.voice("");
  }

  private outside = (e: Event): void => {
    const path = e.composedPath();
    if (this.pickers.isOpen && !this.pickers.inside(path)) this.pickers.close();
    if (this.ring.isOpen && !this.ring.inside(path)) this.ring.close();
    if (this.pop.isOpen && !path.includes(this.pop.el) && !path.includes(this.plusBtn) && !path.includes(this.ta)) this.pop.close();
    if (this.slash.isOpen && !path.includes(this.slash.el) && !path.includes(this.ta)) this.slash.close();
  };

  // --- state from the controller

  setBusy(busy: boolean, steerable = false, steering = false): void {
    this.busy = busy;
    this.steerable = steerable;
    this.steering = steering;
    this.syncSend();
  }
  get dictating(): boolean { return !!this.recording; }
  /** A reason sending is impossible right now (no backend, ...); null when fine. */
  setBlocked(reason: string | null): void { this.blocked = reason; this.syncSend(); }
  setChoices(c: Choices): void { this.pickers.set(c); }
  setEnterToSend(on: boolean): void { this.enterToSend = on; this.syncSend(); }
  focus(): void { this.ta.focus(); }
  setText(t: string): void { this.ta.value = t; this.autosize(); this.syncSend(); if (!t.startsWith("/")) this.slash.close(); }

  clearDraft(): void { this.draftVersion++; this.stopDictation(); this.setText(""); }

  /** How full the agent's context is: the ring whenever the backend says (hidden when it does not), a new-chat suggestion from FULL_AT. */
  setContextFill(fill: Fill | null): void {
    const pct = fill?.pct ?? 0;
    this.ring.set(fill, this.busy);
    if (pct < FULL_AT) this.noteDismissed = false;
    this.longNote.hidden = pct < FULL_AT || this.noteDismissed;
  }

  setChips(chips: ContextChip[], reading = false, error = ""): void {
    this.fileStatus.hidden = !reading && !error;
    setKids(this.fileStatus, reading ? t("attach.reading") : error && [
      h("span.cnote__t", null, error),
      h("button.chip__btn", { type: "button", "aria-label": t("common.dismiss"), onclick: () => this.opts.dismissFileError() }, icon("close")),
    ]);
    this.hasFile = chips.some(c => c.kind === "file" || c.kind === "image");
    this.ta.placeholder = t(this.hasFile ? "attach.describe" : "composer.placeholder");
    this.syncSend();
    this.chipsEl.hidden = chips.length === 0;
    const pic = (c: ContextChip) => c.kind === "area" || c.kind === "image";
    const thumbs = chips.filter(pic).map((c) => this.thumb(c));
    setKids(this.chipsEl, [...chips.filter((c) => !pic(c)).map((c) => this.chip(c)), ...(thumbs.length ? [h("div.cthumbs", null, thumbs)] : [])]);
  }

  private chip(c: ContextChip): HTMLElement {
    const label = c.kind === "selection" ? t("chip.selection") : c.label;
    const tip = c.text ? `${label}: ${c.text.slice(0, 400)}` : label;
    const pin = (c.auto || c.pinned) && c.kind !== "selection"
      ? h("button.chip__btn.chip__pin", { type: "button", "aria-pressed": String(c.pinned), "aria-label": c.pinned ? t("chip.unpin", { label }) : t("chip.keep", { label }), title: c.pinned ? t("chip.pinnedTip") : t("chip.pinTip"), onclick: () => this.opts.onTogglePin(c) }, icon("bookmark"))
      : null;
    const x = h("button.chip__btn.chip__x", { type: "button", "aria-label": t("chip.remove", { label }), title: t("common.remove"), onclick: () => this.opts.onRemoveChip(c) }, icon("close"));
    return h(`div.chip${c.auto ? ".chip--auto" : ""}${c.pinned ? ".chip--pinned" : ""}`, { title: tip },
      h("button.chip__main", { type: "button", ...(c.kind === "file" ? { disabled: true } : { onclick: () => this.opts.open(c.ref), "aria-label": t("chip.open", { label }) }) },
        h("span.chip__i", null, icon(CHIP_ICON[c.kind] ?? "item")), h("span.chip__t", null, label)),
      pin, x);
  }

  /** A selected area or a pasted picture: a small tile, its name as the tooltip, × on its corner. Click: a large preview. */
  private thumb(c: ContextChip): HTMLElement {
    const src = c.image && B64.test(c.image.data) ? `data:image/png;base64,${c.image.data}` : null;
    const label = c.label || t("chip.area");
    const img = src ? h("img.thumb__img", { src, alt: "" }) : h("span.thumb__none", null, icon("area"));
    return h("div.thumb", { title: label },
      src ? h("button.thumb__main", { type: "button", "aria-label": t("chip.preview", { label }), onclick: (e: Event) => this.preview(c, src, e.currentTarget as HTMLElement) }, img)
        : h("div.thumb__main", { role: "img", "aria-label": label }, img),
      h("button.thumb__x", { type: "button", "aria-label": t("chip.remove", { label }), title: t("common.remove"), onclick: () => this.opts.onRemoveChip(c) }, icon("close")));
  }

  /** The picture at panel size over a dimmed panel. Esc, × or a click outside closes it; an area can go to its page. */
  private preview(c: ContextChip, src: string, from: HTMLElement): void {
    const root = this.el.closest(".zmc");
    if (!root) return;
    const label = c.label || t("chip.area");
    const close = () => { box.remove(); from.focus(); };
    const go = c.kind === "image" ? null : c.ref.annotationKey ? t("chip.goAnnotation") : t("chip.goPage"); // a pasted picture lives nowhere in Zotero
    const shut = h("button.lb__x", { type: "button", "aria-label": t("chip.closePreview"), title: t("chip.closeTip"), onclick: close }, icon("close")) as HTMLButtonElement;
    // Sized in px from the panel, so the frame is exactly the picture and the × sits on its corner.
    const r = root.getBoundingClientRect();
    const img = h("img.lb__img", { src, alt: label, style: `max-width: ${Math.max(80, r.width - 32)}px; max-height: ${Math.max(80, r.height - 120)}px` });
    const box = h("div.lb", {
      role: "dialog", "aria-modal": "true", "aria-label": label,
      onclick: (e: Event) => { if (e.target === box) close(); },
      onkeydown: (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); close(); } },
    },
      h("div.lb__pic", null, img, shut),
      h("div.lb__cap", null, h("span", null, label),
        go ? h("button.lnk", { type: "button", onclick: () => { close(); this.opts.open(c.ref); } }, icon("external"), go) : null));
    root.appendChild(box);
    shut.focus();
  }



  // --- typing

  private autosize(): void {
    const ta = this.ta;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 168)}px`;
  }

  private onInput(): void {
    if (!this.recording && !this.voiceStatus.hidden) this.voice("");
    this.autosize();
    this.syncSend();
    const caret = this.ta.selectionStart ?? this.ta.value.length;
    const before = this.ta.value.slice(0, caret);
    // `/query` as the whole message so far opens the `/` menu.
    const sl = /^\/([^\s/]{0,40})$/.exec(before);
    if (sl) { this.pop.close(); this.pickers.close(); this.slash.show(sl[1] as string); return; }
    this.slash.close();
    // `@query` right before the caret opens the search.
    const m = /(^|\s)@([^\s@]{0,40})$/.exec(before);
    if (m) {
      this.atStart = (m.index ?? 0) + (m[1] as string).length;
      if (!this.pop.isOpen) this.pop.open("at");
      this.pop.query(m[2] as string);
    } else if (this.pop.isOpen && this.atStart >= 0) {
      this.pop.close();
    }
  }

  private onKey(e: KeyboardEvent): void {
    if (e.isComposing || e.keyCode === 229) return; // an IME is picking a character
    if (this.recording && e.key === "Escape") { e.preventDefault(); this.toggleDictation(); return; }
    if (this.slash.handleKey(e)) { e.preventDefault(); return; }
    if (this.pop.isOpen && this.atStart >= 0 && this.pop.handleKey(e)) { e.preventDefault(); return; }
    const mod = e.metaKey || e.ctrlKey;
    if (e.key === "Enter" && (this.enterToSend ? !e.shiftKey && !e.altKey && !mod : mod)) {
      e.preventDefault();
      if (!e.repeat) this.send();
    } else if (e.key === "Escape" && this.busy) {
      e.preventDefault();
      this.opts.onStop();
    }
  }

  private syncSend(): void {
    const has = this.ta.value.trim().length > 0;
    const blocked = !!this.blocked || !!this.recording || !this.fileStatus.hidden;
    const stop = this.busy;
    this.steerBtn.hidden = !(stop && has && this.steerable && this.opts.onSteer);
    this.steerBtn.disabled = this.steering || blocked;
    this.sendBtn.className = stop ? "send send--stop" : "send";
    this.sendBtn.setAttribute("aria-label", stop ? t("composer.stop") : t("keys.send"));
    const key = this.enterToSend ? "Enter" : isMac() ? "⌘Enter" : "Ctrl+Enter";
    this.sendBtn.title = stop ? t("composer.stopTip") : this.blocked ?? t("composer.sendTip", { keys: key });
    this.ta.setAttribute("aria-keyshortcuts", this.enterToSend ? "Enter" : "Control+Enter Meta+Enter");
    this.sendBtn.disabled = !stop && ((!has && !this.hasFile) || blocked);
    this.sendBtn.replaceChildren(icon(stop ? "stop" : "send"));
  }

  private send(): void {
    // A send shortcut while reading a reply may steer it, but must never stop it.
    if (this.busy && (this.steerBtn.hidden || this.steerBtn.disabled)) return;
    const text = this.ta.value.trim() || (this.hasFile ? t("attach.describe") : "");
    if (!text || this.blocked || this.recording || !this.fileStatus.hidden) return;
    this.pop.close();
    this.slash.close();
    if (this.busy) this.opts.onSteer?.(text);
    else this.opts.onSend(text);
  }

  // --- the `/` menu

  /** A skill or prompt fills the message box (Enter again sends, or add a sentence first); a command runs at once. */
  private pickSlash(it: SlashItem): void {
    this.slash.close();
    if (it.insert !== undefined) {
      this.setText(it.insert);
      this.ta.setSelectionRange(it.insert.length, it.insert.length);
      this.ta.focus();
    } else {
      this.setText("");
      it.run?.();
    }
  }

  // --- search

  private togglePlus(): void {
    if (this.pop.isOpen) { this.pop.close(); return; }
    this.atStart = -1;
    this.pickers.close();
    this.pop.open("plus");
    this.plusBtn.setAttribute("aria-expanded", "true");
  }

  private afterPopClose(): void {
    this.plusBtn.setAttribute("aria-expanded", "false");
    if (this.atStart < 0) this.ta.focus();
    this.atStart = -1;
  }

  private async pickHit(hit: ItemHit): Promise<void> {
    const version = this.draftVersion;
    if (this.atStart >= 0) { // remove "@query" from the draft
      const v = this.ta.value;
      this.setText(v.slice(0, this.atStart) + v.slice(this.ta.selectionStart ?? v.length).replace(/^\s/, ""));
      this.ta.setSelectionRange(this.atStart, this.atStart);
    }
    this.pop.close();
    try {
      const chip = await this.opts.chipFor(hit);
      if (version !== this.draftVersion) return;
      this.opts.onAddChip(chip);
    } catch (e) {
      if (version !== this.draftVersion) return;
      this.chipsEl.hidden = false;
      const err = h("div.cerr", { role: "alert" }, t("composer.addFailed", { title: hit.title, error: errMessage(e) }));
      this.chipsEl.appendChild(err);
      env.win.setTimeout(() => err.remove(), 5000);
    }
    this.ta.focus();
  }
}
