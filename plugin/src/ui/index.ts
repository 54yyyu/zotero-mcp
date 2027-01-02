// The panel: `mountPanel(root, host)` renders into a shadow root and returns its handle. This file wires
// the parts together: header, the feed and composer (the chat), and the other screens. The conversation is
// in chat.ts, setup health in health.ts, and the DOM of each part in messages / composer / views.
import type { BackendId, Catalog, ContextChip, MountPanel, PanelHost, SavedSession, ZoteroRef } from "../types.ts";
import { STYLES } from "./styles.ts";
import { Look } from "./appearance.ts";
import { clear, cleanTitle, clip, copyText, env, errMessage, h, icon, initEnv, setKids } from "./dom.ts";
import { Composer } from "./composer.ts";
import { dropAttachments, fileChips, pickFiles } from "./attachments.ts";
import { chatStats, contextFill, sentLine } from "./economy.ts";
import type { Choices, SlashItem } from "./composer.ts";
import type { Chat } from "./chat.ts";
import { ChatTabs, type ChatTab } from "./chat-tabs.ts";
import { Conversations } from "./conversations.ts";
import { ChipState } from "./context.ts";
import { BLOCKING, Health } from "./health.ts";
import { Feed } from "./messages.ts";
import { openSideQuestion } from "./side-question.ts";
import { answerNote } from "./notes.ts";
import { answerText, promptFor } from "./transcript.ts";
import { settingsView } from "./settings.ts";
import { ownProviders } from "./settings-model.ts";
import { BACKEND_LABEL, BACKENDS, emptyState, historyView, setupCard, statusView } from "./views.ts";
import { welcomeView } from "./welcome.ts";
import { enabledSkills, invocationText, parseInvocation, pinned, skillPath } from "./skills-model.ts";
import { resolveLanguage, setLanguage, t } from "../i18n.ts";

type View = "chat" | "history" | "settings" | "status" | "welcome";


export const mountPanel: MountPanel = (root, host) => {
  initEnv(root);
  return new Panel(root, host).handle;
};

class Panel {
  readonly handle: ReturnType<MountPanel>;
  private root: ShadowRoot;
  private host: PanelHost;
  private conversations: Conversations;
  private get chat(): Chat { return this.conversations.current; }
  private selected: ChatTab = {};
  private tabs: ChatTab[] = [this.selected];
  private tabBar!: ChatTabs;
  private closedDrafts = new Map<string, Pick<ChatTab, "draft" | "chips">>();
  private health: Health;
  private chips: ChipState;
  // Drawn by build(), and again when the interface language changes (relabel).
  private feed!: Feed;
  private composer!: Composer;
  private app!: HTMLElement;
  private chatEl!: HTMLElement;
  private viewEl!: HTMLElement;
  private setupSlot!: HTMLElement;
  private statusBtn!: HTMLButtonElement;
  private accountEl!: HTMLElement;
  private historyBtn!: HTMLButtonElement;
  /** The inline rename input while it is open; render() must leave it alone. */
  private titleInput: HTMLInputElement | null = null;
  private look!: Look;

  private view: View = "chat";
  private activeView: { render?: () => void; refresh?: () => void; activityChanged?: (s: SavedSession) => void; paperChanged?: () => void } | null = null;
  private pendingRender = false;
  private emptyShown: boolean | null = null;
  private autoPicked = false;
  private disposers: (() => void)[] = [];
  private viewers = new Set<Window>();
  private catalogs = new Map<BackendId, Catalog>();
  /** What decides which agent runs and whether it can (agentKey): a settings change that leaves it alone starts no check and closes no session. */
  private agentKey = "";
  private seenImage: string;

  constructor(root: ShadowRoot, host: PanelHost) {
    this.root = root;
    this.host = host;
    this.chips = new ChipState(host);
    this.seenImage = host.getSettings().appearance.image;
    this.health = new Health(host, () => this.onHealth());
    this.conversations = new Conversations({
      host,
      codexUsesApiKey: () => this.codexUsesApiKey(),
      activityChanged: (s) => {
        this.updateTab(s);
        this.activeView?.activityChanged?.(s);
      },
      onChange: () => this.scheduleRender(),
      blockReason: () => this.health.blockReason(),
      turnEnded: (stop) => this.feed.announce(stop === "end_turn" ? t("chat.answerFinished") : t("chat.turnEnded")),
      setupFailed: () => void this.health.refresh(),
      sessionChanged: () => void this.loadCatalog(false), // the pickers; a session that came up has also said what its agent offers
      shownChanged: () => this.refreshChips(),
      expand: (text, cwd) => this.expand(text, cwd),
    });
    this.applyLanguage();
    this.agentKey = this.readAgentKey();
    this.build();

    this.disposers.push(host.onContextChange(() => { this.refreshChips(); this.activeView?.paperChanged?.(); }), host.onThemeChange(() => { this.app.dataset.theme = host.theme(); }),
      host.onSettingsChange(() => this.onOutsideSettings()));
    if (host.onHistoryClear) this.disposers.push(host.onHistoryClear(() => this.onCleared()));
    this.refreshChips();
    this.onHealth();
    this.applyBehavior();
    void this.loadCatalog(false);
    this.render();
    void this.health.refresh();
    if (!host.getSettings().welcomed) this.show("welcome");

    this.handle = {
      dispose: () => this.dispose(),
      focusComposer: () => { if (this.view !== "welcome") this.show("chat"); if (this.view === "chat") this.composer.focus(); },
      runPrompt: (slot) => this.runPinned(slot),
      stopDictation: () => this.composer.stopDictation(),
    };
  }

  /** The DOM: header, feed, composer, the view host. The chat, its session and the chips live outside it. */
  private build(): void {
    const { root, host } = this;
    this.setupSlot = h("div.setupslot");
    this.accountEl = h("span.stat__t");
    this.feed = new Feed({
      imageLoader: () => {
        const cwd = this.chat.saved?.cwd;
        return {
          load: cwd && host.chatImage ? (path, full) => host.chatImage!(cwd, path, full) : undefined,
          copy: host.copyChatImage,
          open: () => {
            const w = host.openImageWindow ? host.openImageWindow() : env.win.open("about:blank", "_blank", "popup,width=820,height=700");
            if (!w) throw new Error("Window unavailable");
            this.viewers.add(w);
            w.addEventListener("unload", () => this.viewers.delete(w), { once: true });
            return w;
          },
        };
      },
      open: (t) => void this.open(t),
      copy: (t) => void copyText(t),
      revise: (id, mode) => this.revise(id, mode),
      retry: (id) => this.chat.retry(id),
      answer: (turn, pid, oid) => this.chat.answerPermission(turn, pid, oid),
      checkSetup: () => this.show("status"),
      saveFile: (n, d, m) => host.saveFile(n, d, m),
      saveNote: (n) => {
        const chat = this.chat.saved;
        if (!chat) throw new Error(t("chat.answerGone"));
        return host.saveNote({ ...n, chat: { id: chat.id, title: chat.title } });
      },
      saveAnswer: async (id) => {
        const m = this.chat.tr.messages.find((x) => x.id === id);
        const chat = this.chat.saved;
        if (!chat || m?.role !== "assistant") throw new Error(t("chat.answerGone"));
        const question = [promptFor(this.chat.tr, id)?.text, ...m.blocks.flatMap((b) => b.type === "steer" ? [b.text] : [])].filter(Boolean).join("\n\n");
        const { backend, model } = this.choices();
        return host.saveNote({ ...answerNote(answerText(m), question), chat: { id: chat.id, title: chat.title },
          polish: { question, backend, model, keyLogin: backend === "codex" && (this.codexUsesApiKey() || /api key/i.test(this.chat.session?.account ?? "")) } });
      },
      askAside: (id, selection) => {
        const m = this.chat.tr.messages.find(x => x.id === id);
        if (m?.role !== "assistant") return this.warn(t("chat.answerGone"));
        // Snapshot only the chosen passage or the originating turn before the main tab can change.
        const context = selection || [promptFor(this.chat.tr, id)?.text,
          ...m.blocks.flatMap(b => b.type === "steer" ? [b.text] : []), answerText(m)].filter(Boolean).join("\n\n");
        const { backend, model } = this.choices();
        const keyLogin = backend === "codex" && (this.codexUsesApiKey() || /api key/i.test(this.chat.session?.account ?? ""));
        let win: Window | null = null;
        try {
          win = host.openSideWindow ? host.openSideWindow() : env.win.open("about:blank", "_blank", "popup,width=480,height=610");
          if (!win) throw new Error();
          const popup = win;
          this.viewers.add(popup);
          popup.addEventListener("unload", () => this.viewers.delete(popup), { once: true });
          openSideQuestion({
            win: popup, host, theme: host.theme(), context, selection: !!selection, agy: backend === "antigravity",
            open: (target) => void this.open(target),
            ask: (history, question, signal, attachments) => {
              if (!host.askSide) return Promise.reject(new Error("side.unsupported"));
              return host.askSide({ backend, model, keyLogin, context, history, question, attachments }, signal);
            },
          });
        } catch {
          win?.close();
          this.warn(t("side.failed"));
        }
      },
      explain: () => this.send(t("answer.explainPrompt"), false), // the last answer again, the way a good teacher would start
    }, (chatZoom) => {
      const appearance = { ...host.getSettings().appearance, chatZoom };
      void host.setSettings({ appearance }).catch((e) => this.feed.announce(t("settings.saveFailed", { error: errMessage(e) })));
    });
    this.composer = new Composer({
      dictate: host.dictate,
      search: (q) => host.search(q),
      chipFor: (hit) => host.chipFor(hit),
      open: (t) => void this.open(t),
      onSend: (t) => this.send(t),
      onSteer: (text) => void this.steer(text),
      onStop: () => void this.chat.stop(),
      onAddChip: (c) => { this.chips.add(c); this.refreshChips(); },
      onDrop: data => this.attach(existing => dropAttachments(data, host, existing)),
      onFiles: files => void this.attach(async existing => fileChips(files ?? await pickFiles(env.doc, host), host, existing)),
      dismissFileError: () => { this.chips.attachmentError = ""; this.refreshChips(); this.composer.focus(); },
      onRemoveChip: (c) => { this.chips.remove(c); this.refreshChips(); },
      onTogglePin: (c) => { this.chips.togglePin(c); this.refreshChips(); },
      onPick: (kind, id) => void this.pick(kind, id),
      loadChoices: async () => {
        const chat = this.chat;
        // An old cached catalog predates Fast. Use the active subscription's actual capabilities.
        if (chat.backend === "codex" && host.getSettings().auth.codex === "subscription" && !this.health.blockReason()) await chat.ensureSession();
        else await this.loadCatalog(true);
        return this.choices();
      },
      switchAgent: (id) => this.switchAgent(id),
      hasMessages: () => this.chat.tr.messages.length > 0,
      onFirstFocus: () => { if (!this.chat.session && !this.chat.starting && !this.health.blockReason()) void this.chat.ensureSession().catch(() => {}); },
      checkSetup: () => this.show("status"),
      onNewChat: () => void this.newChat(),
      contextInfo: () => ({ stats: chatStats(this.chat.tr), showCost: host.getSettings().showUsage, sent: sentLine(this.chat.lastContext), canCompact: !!this.chat.session?.canCompact }),
      onCompact: () => void this.chat.compact(),
      slashItems: () => this.slashItems(),
    });

    const btn = (label: string, ic: Parameters<typeof icon>[0], onclick: () => void) =>
      h("button.iconbtn", { type: "button", "aria-label": label, title: label, onclick }, icon(ic)) as HTMLButtonElement;
    this.titleInput = null;
    this.tabBar = new ChatTabs({
      activate: (tab, keyboard) => void this.chooseTab(tab, { keyboard }),
      close: (tab) => void this.closeTab(tab),
      rename: () => this.view === "chat" ? this.editTitle() : this.show("chat"),
      activity: (id) => this.conversations.find(id)?.activity ?? null,
    });
    this.historyBtn = btn(t("history.title"), "history", () => this.show(this.view === "history" ? "chat" : "history"));
    this.statusBtn = h("button.stat", { type: "button", onclick: () => this.show(this.view === "status" ? "chat" : "status") }, h("span.stat__dot"), this.accountEl) as HTMLButtonElement;
    const hd = h("header.hd", null,
      btn(t("header.close"), "close", () => (root.host ?? this.app).dispatchEvent(new env.win.CustomEvent("zmc-close", { bubbles: true, composed: true }))),
      btn(t("common.newChat"), "plus", () => void this.newChat()), this.historyBtn,
      h("div.hd__fill", null, this.tabBar.el), this.statusBtn,
      btn(t("settings.title"), "gear", () => this.show(this.view === "settings" ? "chat" : "settings")));
    this.chatEl = h("div.chat", null, this.feed.el, h("div.dock", null, this.setupSlot, this.composer.el));
    this.viewEl = h("div.viewhost", { hidden: true });
    this.app = h("div.zmc", { dataset: { theme: host.theme(), view: "chat" }, onkeydown: (e: KeyboardEvent) => this.onKey(e) }, hd, h("div.body", null, this.chatEl, this.viewEl));
    this.look = new Look(this.app, host);
    this.look.apply();
    root.append(h("style", { text: STYLES }), this.app);
  }

  /** The setting, else Zotero's language; true when it changed. */
  private applyLanguage(): boolean { return setLanguage(resolveLanguage(this.host.getSettings().uiLanguage, this.host.locale())); }

  /** The interface language changed: everything is drawn again in it. The chat, its session, the chips and the draft stay. */
  private relabel(): void {
    const draft = this.composer.ta.value;
    const view = this.view;
    if (view === "chat") this.selected.position = this.feed.capturePosition();
    this.tabBar.dispose();
    this.composer.dispose();
    clear(this.root);
    this.emptyShown = null;
    this.build();
    this.composer.setText(draft);
    this.refreshChips();
    this.applyBehavior();
    this.render();
    this.show(view, view === "settings" ? "#look" : undefined);
    if (view === "chat") this.feed.restorePosition(this.selected.position);
  }

  // ───────────────────────────── screens ─────────────────────────────

  /** `at`: a card to scroll to (the empty state's Edit opens Settings at Skills and prompts). */
  private show(v: View, at?: string): void {
    if (v !== "chat") this.composer.stopDictation();
    this.conversations.cancelOpen();
    // Until the welcome is finished or skipped it stands in for the chat.
    if (v === "chat" && !this.host.getSettings().welcomed) v = "welcome";
    const returning = this.view !== "chat" && v === "chat";
    if (this.view === "chat" && v !== "chat") this.selected.position = this.feed.capturePosition();
    this.view = v;
    this.app.dataset.view = v;
    this.chatEl.hidden = v !== "chat";
    this.viewEl.hidden = v === "chat";
    this.historyBtn.setAttribute("aria-pressed", String(v === "history"));
    this.statusBtn.setAttribute("aria-pressed", String(v === "status"));
    this.activeView = null;
    clear(this.viewEl);
    if (v === "chat") {
      this.composer.focus();
      if (returning) this.feed.restorePosition(this.selected.position);
      return;
    }
    const back = () => this.show("chat");
    const host = this.host;
    const screen =
      v === "history" ? historyView(host, {
        current: () => this.chat.saved?.id ?? null, back, resume: (s) => void this.openSaved(s),
        live: (id) => this.conversations.find(id),
        renamed: (s) => this.updateTab(s),
        deleted: (id) => {
          this.closedDrafts.delete(id);
          const tab = this.tabs.find((x) => x.session?.id === id);
          if (tab) void this.closeTab(tab, true);
        },
      })
      : v === "welcome" ? welcomeView(host, this.health, { done: () => void this.finishWelcome(), recheck: () => void this.health.refresh(), changed: () => this.onSettings(), openSettings: () => this.show("settings") })
      : v === "status" ? statusView(host, { back, initial: this.health.checks, openSettings: () => this.show("settings"), changed: (c) => this.health.set(c) })
      : settingsView(host, { back, statuses: () => this.health.statuses, refreshStatuses: () => void this.health.refreshStatuses().then(() => this.activeView?.render?.()), changed: () => this.onSettings(), cleared: host.onHistoryClear ? undefined : () => this.onCleared(), look: this.look,
        createSkill: () => void this.newChat().then(() => { this.composer.setText("/create-skill "); this.composer.focus(); }) });
    this.activeView = screen;
    this.viewEl.append(screen.el);
    this.activeView.refresh?.();
    (this.viewEl.querySelector(".vw__head button, .wcard--on") as HTMLElement | null)?.focus({ preventScroll: true });
    if (at) this.viewEl.querySelector(at)?.scrollIntoView({ block: "start" });
  }

  private onKey(e: KeyboardEvent): void {
    if (this.view === "chat" && e.ctrlKey && !e.altKey && !e.metaKey && !e.shiftKey && e.key === "0" && !e.defaultPrevented) {
      e.preventDefault();
      e.stopPropagation();
      this.feed.resetZoom();
      return;
    }
    if (e.key !== "Escape" || this.view === "chat" || this.view === "welcome" || e.defaultPrevented || (e.target as HTMLElement | null)?.tagName === "SELECT") return;
    e.preventDefault();
    this.show("chat");
  }

  /** Rename the open chat: an inline input in the header. Enter saves (and locks), Esc and a click away cancel, an empty change does nothing. */
  private editTitle(): void {
    this.conversations.cancelOpen();
    const saved = this.chat.saved;
    if (!saved || this.titleInput) return;
    const wrap = this.tabBar.el.parentElement;
    if (!wrap) return;
    const input = h("input.input.hd__title-input", { type: "text", value: saved.title, maxlength: "120", "aria-label": t("header.renameTip") }) as HTMLInputElement;
    let closed = false;
    const done = (save: boolean) => {
      if (closed) return;
      closed = true;
      const name = cleanTitle(input.value);
      input.remove();
      this.titleInput = null;
      this.tabBar.el.hidden = false;
      if (save && name && name !== saved.title) void this.chat.rename(name).catch((e) => this.warn(t("header.renameFailed", { error: errMessage(e) })));
      else this.render();
    };
    input.addEventListener("keydown", (e) => {
      // An Enter or Esc that belongs to an IME (Chinese, Japanese, Korean: picking a candidate) is not ours; keyCode 229 is WebKit's older way to say so.
      if (e.isComposing || e.keyCode === 229) { e.stopPropagation(); return; }
      if (e.key === "Enter") { e.preventDefault(); done(true); }
      else if (e.key === "Escape") { e.preventDefault(); done(false); }
      e.stopPropagation(); // the panel's own Escape handler closes views; this Esc only closes the edit
    });
    input.addEventListener("blur", () => done(false));
    this.tabBar.el.hidden = true;
    this.titleInput = input;
    wrap.append(input);
    input.focus();
    input.select();
  }

  /** A notice in the chat that is not saved with it. */
  private warn(message: string): void { this.chat.dispatch({ t: "notice", level: "warn", message }, false); }

  /** Confirm in the panel. Until the store commits, both the message list and the draft stay as they were. */
  private revise(id: string, mode: "edit" | "undo"): void {
    const chat = this.chat;
    const questions = chat.tr.messages.filter((m) => m.role === "user");
    const index = questions.findIndex((m) => m.id === id);
    const question = questions[index];
    if (!question || !chat.saved || this.app.querySelector(".rewind")) return;
    const original = this.root.activeElement as HTMLElement | null;
    const reason = () => {
      if (chat.busy) return t("question.busy");
      if (this.chips.reading) return t("attach.reading");
      const attached = this.chips.current().some((c) => (!c.auto || c.pinned) && !chat.isShown(c));
      return this.composer.ta.value.trim() || this.composer.dictating || attached ? t("question.draft") : "";
    };
    const problem = reason();
    const title = t(mode === "edit" ? "question.edit" : "question.undo");
    const unsupported = question.chips.filter((c) => c.kind === "file" || c.kind === "image" || c.kind === "area" || (c.text?.length ?? 0) >= 2000);
    const note = h("div.rewind__note", { role: "status" }, problem || t("question.remove", { n: questions.length - index }));
    const cancel = h("button.btn.btn--sm.rewind__cancel", { type: "button" }, problem ? t("common.done") : t("common.cancel")) as HTMLButtonElement;
    const confirm = h("button.btn.btn--sm.btn--danger.rewind__confirm", { type: "button", hidden: !!problem }, t("question.confirm")) as HTMLButtonElement;
    const overlay = h("div.rewind", null, h("section.rewind__box", { role: "alertdialog", "aria-modal": "true", "aria-label": title, "aria-describedby": "rewind-detail" },
      h("h3", null, title), h("div.rewind__quote", null, clip(question.text, 140)),
      h("div.rewind__detail", { id: "rewind-detail" }, note, !problem && h("div", null, t("question.rewind")),
        !problem && !!unsupported.length && h("div", null, t(unsupported.some(c => c.kind === "file") ? "attach.missing" : "question.files"))),
      h("div.rewind__actions", null, cancel, confirm)));
    const siblings = [...this.app.children];
    for (const el of siblings) el.setAttribute("inert", "");
    this.app.appendChild(overlay);
    const dismiss = (restore = true) => {
      overlay.remove();
      for (const el of siblings) el.removeAttribute("inert");
      if (restore) original?.focus({ preventScroll: true });
    };
    overlay.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" && e.key !== "Tab") return;
      e.preventDefault();
      e.stopPropagation();
      if (cancel.disabled) return;
      if (e.key === "Escape") dismiss();
      else (this.root.activeElement === cancel && !confirm.hidden ? confirm : cancel).focus();
    });
    cancel.onclick = () => dismiss();
    cancel.focus();
    confirm.onclick = async () => {
      if (confirm.disabled || confirm.hidden || chat !== this.chat || !overlay.isConnected) return;
      const blocked = reason();
      cancel.disabled = confirm.disabled = true;
      const ok = !blocked && await chat.rewind(id).catch(() => false);
      if (!ok || chat !== this.chat) {
        note.textContent = blocked || t("question.failed");
        confirm.hidden = true;
        cancel.disabled = false;
        cancel.focus();
        return;
      }
      dismiss(false);
      this.chips = new ChipState(this.host);
      // A different paper may now be open. Only restore sources that can still be represented faithfully.
      this.chips.restore(question.chips.filter((c) => !unsupported.includes(c)));
      this.composer.setText(question.text);
      this.feed.clear();
      this.refreshChips();
      this.syncPickers();
      this.render();
      this.feed.toBottom(false);
      this.composer.focus();
      const end = question.text.length;
      this.composer.ta.setSelectionRange(mode === "edit" ? end : 0, end);
    };
  }

  private async finishWelcome(): Promise<void> {
    await this.host.setSettings({ welcomed: true });
    this.show("chat");
    if (!env.win.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      this.chatEl.animate?.([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: 360, easing: "ease-out" });
      this.root.querySelector(".empty .mark")?.classList.add("mark--hello");
    }
  }

  private async open(target: string | ZoteroRef): Promise<void> {
    try { await this.host.open(target); } catch (e) { this.warn(t("chat.openFailed", { error: errMessage(e) })); }
  }

  private async newChat(): Promise<void> {
    await this.chooseTab({});
  }

  /**
   * Clear history deletes the open chat with the rest, as deleting it in the history list does. Left open it would keep
   * saving: the list would get it back holding only what came after the clear.
   */
  private onCleared(): void {
    const previous = this.chat;
    this.conversations.clear();
    this.closedDrafts.clear();
    this.selected = {};
    this.tabs = [this.selected];
    if (previous !== this.chat) this.bindChat();
    else this.render();
    if (this.view === "history") this.activeView?.refresh?.();
  }

  private updateTab(session: SavedSession): void {
    const tab = this.tabs.find((x) => x.session?.id === session.id);
    if (!tab) return;
    tab.session = session;
    if (!this.titleInput) this.tabBar.update(this.tabs, this.selected);
  }

  private bindChat(): void {
    this.composer.clearDraft();
    if (this.selected.draft) this.composer.setText(this.selected.draft);
    this.chips = this.selected.chips ?? new ChipState(this.host);
    this.selected.draft = undefined;
    this.selected.chips = undefined;
    this.feed.clear();
    this.refreshChips();
    this.syncPickers();
    this.render();
  }

  private async openSaved(s: SavedSession): Promise<void> {
    const tab = this.tabs.find((x) => x.session?.id === s.id) ?? { session: s, ...this.closedDrafts.get(s.id) };
    await this.chooseTab(tab, { history: true });
  }

  private async chooseTab(tab: ChatTab, options: { history?: boolean; keyboard?: boolean; closing?: boolean } = {}): Promise<void> {
    const old = this.selected;
    const previous = this.chat;
    if (old !== tab) {
      if (tab.session) {
        if (!await this.conversations.open(tab.session)) return;
        this.closedDrafts.delete(tab.session.id);
      } else this.conversations.newChat();
      old.session = previous.saved ?? undefined;
      old.draft = this.composer.ta.value;
      old.chips = this.chips;
      if (this.view === "chat") old.position = this.feed.capturePosition();
      // The untouched initial composer is a placeholder when opening History.
      if (options.closing || (options.history && !old.session && !old.draft && !old.chips?.hasAttachments)) {
        this.removeTab(old);
      }
      this.selected = tab;
      if (!this.tabs.includes(tab)) this.tabs.push(tab);
      this.bindChat();
    }
    // A history entry means reopen at the newest message. A tab means resume reading.
    if (options.history) tab.position = undefined;
    const visible = this.view === "chat";
    this.show("chat");
    if (visible && (old !== tab || options.history)) this.feed.restorePosition(tab.position);
    if (options.keyboard) this.tabBar.focusCurrent();
  }

  private removeTab(tab: ChatTab, deleted = false): void {
    this.tabs = this.tabs.filter((x) => x !== tab);
    if (!deleted && tab.session && (tab.draft || tab.chips?.hasAttachments)) {
      this.closedDrafts.set(tab.session.id, { draft: tab.draft, chips: tab.chips });
    }
  }

  private async closeTab(tab: ChatTab, deleted = false): Promise<void> {
    const index = this.tabs.indexOf(tab);
    if (index < 0) return;
    const active = tab === this.selected;
    const draft = active ? this.composer.ta.value : tab.draft;
    const chips = active ? this.chips : tab.chips;
    if (!tab.session && (draft || chips?.hasAttachments) && !env.win.confirm(t("tabs.discard"))) return;
    this.conversations.cancelOpen();
    if (!active) {
      this.removeTab(tab, deleted);
      this.tabBar.update(this.tabs, this.selected);
      return;
    }
    const next = this.tabs[index + 1] ?? this.tabs[index - 1];
    if (deleted) {
      // Never leave a deleted transcript visible while a neighbour loads from disk.
      this.chat.forget();
      this.conversations.newChat();
      this.tabs.splice(index, 1, this.selected = {});
      this.bindChat();
      if (!next) { this.show("chat"); return; }
    }
    await this.chooseTab(next ?? {}, { closing: true });
  }

  // ───────────────────────────── health and settings ─────────────────────────────

  /** The doctor or the backend list changed: the dot, the label, the empty state and whether Send works. */
  private onHealth(): void {
    const s = this.host.getSettings();
    const st = this.health.backend();
    this.statusBtn.dataset.state = this.health.state;
    // Say plainly who pays: a subscription's account name, or "API key". pi and OpenCode have neither: they use the providers set up in them.
    const label = s.backend === "custom" ? s.customAgent?.label || t("agent.custom.label") : ownProviders(s.backend) ? BACKEND_LABEL[s.backend] : s.auth[s.backend] === "api-key" ? t("header.apiKey", { agent: BACKEND_LABEL[s.backend] }) : st?.account || t("header.subscription", { agent: BACKEND_LABEL[s.backend] });
    this.accountEl.textContent = label;
    const bad = this.health.failing;
    const tip = { ok: t("status.allSet"), checking: t("common.checking"), unknown: t("header.statusUnknown"), warn: "", bad: "" }[this.health.state] || bad.map((c) => c.label).join(", ");
    this.statusBtn.title = t("header.statusTip", { status: tip });
    this.statusBtn.setAttribute("aria-label", t("header.statusLabel", { account: label, status: tip }));
    this.composer.setBlocked(this.health.blockReason());
    this.syncPickers(); // the agents' status dots
    this.paintEmpty();
    if (this.view === "welcome") {
      this.autoPick();
      this.activeView?.render?.();
    }
  }

  /** On the welcome, once the agents are known: if the chosen one is not usable and another is, start with that one. */
  private autoPick(): void {
    const st = this.health.statuses;
    if (this.autoPicked || !st) return;
    this.autoPicked = true;
    const chosen = this.host.getSettings().backend;
    const alt = st.find((b) => b.available);
    if (st.find((b) => b.id === chosen)?.available || !alt) return;
    void this.host.setSettings({ backend: alt.id }).then(() => { this.onSettings(); void this.health.refresh(); });
  }

  /** The agent, how it signs in, a custom agent's command and the folder chats run in. */
  private readAgentKey(): string {
    const s = this.host.getSettings();
    return JSON.stringify([s.backend, s.auth, s.claudeProfile, s.customAgent ?? null, s.chatFolder]);
  }

  private onSettings(): void {
    if (this.applyLanguage()) this.relabel();
    this.onHealth();
    this.applyBehavior();
    const key = this.readAgentKey();
    if (key !== this.agentKey) {
      this.agentKey = key;
      this.catalogs.delete("custom");
      this.catalogs.delete("claude-code");
      // An empty chat has no history to protect: a changed agent takes effect at once, also over a session still starting
      // (the panel starts one as soon as it opens, and that one was for the agent chosen before).
      if (!this.chat.tr.messages.length && (this.chat.session || this.chat.starting) && !this.chat.sending) void this.chat.closeSession();
      void this.health.refreshStatuses();
    }
    void this.loadCatalog(false);
  }

  /** Saved elsewhere (Zotero's Settings pane, another window): the look, the behaviour, the pickers and an open settings screen follow. */
  private onOutsideSettings(): void {
    const image = this.host.getSettings().appearance.image;
    if (image !== this.seenImage) { this.seenImage = image; this.look.setImage(null); } else this.look.apply(); // a new picture is read again
    this.onSettings();
    if (this.view === "settings") this.activeView?.render?.();
  }

  private codexUsesApiKey(): boolean {
    return /api key/i.test(this.health.statuses?.find((st) => st.id === "codex")?.account ?? "");
  }

  /** Show the live session's choices when available, otherwise use saved preferences and the catalog. */
  private choices(): Choices {
    const s = this.host.getSettings();
    const b = this.chat.backend;
    const sess = this.chat.session;
    const cat = this.catalogs.get(b);
    const saved = (k: "model" | "mode" | "effort") => s[k][b] || cat?.[k];
    // The agent's own default: what this session started on by itself, else what a probe session started on.
    const defaultModel = (sess?.backend === b ? sess.defaultModel() : undefined) ?? cat?.model;
    const profile = !sess && b === "claude-code" && s.claudeProfile && s.auth[b] === "api-key";
    const pinned = profile ? this.health.statuses?.find(st => st.id === b)?.profileModel : undefined;
    return {
      backend: sess?.backend ?? b,
      ...(b === "codex" && s.auth.codex === "subscription" && !this.codexUsesApiKey()
        ? { fast: sess?.currentFast?.() ?? null } : {}),
      agents: BACKENDS.map((id) => {
        const st = this.health.statuses?.find((x) => x.id === id);
        return { id, label: BACKEND_LABEL[id], available: st?.available, reason: st?.reason };
      }),
      defaultEffort: this.catalogs.get(sess?.backend ?? b)?.effort,
      models: sess?.models() ?? cat?.models ?? [], model: sess ? sess.currentModel() : saved("model"), defaultModel,
      efforts: sess?.efforts() ?? cat?.efforts ?? [], effort: sess ? sess.currentEffort() : saved("effort"),
      ...(profile ? { models: pinned ? [{ id: pinned, name: pinned }] : [], model: pinned, defaultModel: pinned,
        efforts: [], effort: undefined, defaultEffort: undefined } : {}),
      modes: sess?.modes() ?? cat?.modes ?? [], mode: sess ? sess.currentMode() : saved("mode"),
    };
  }

  private syncPickers(): void { this.composer.setChoices(this.choices()); }

  /** The chosen backend's models, modes and efforts. `strict`: let a failure reach the caller (a picker menu shows it). */
  private async loadCatalog(strict: boolean): Promise<void> {
    const b = this.host.getSettings().backend;
    if (b === "custom" && !strict) return this.syncPickers();
    if (this.catalogs.has(b) || this.chat.session?.backend === b) return this.syncPickers();
    // What is already known (read from a session before, kept by the host) costs nothing. Reading one starts an agent, so
    // that is left to a menu being opened (`strict`), and even then a session already starting is waited for instead.
    const known = await this.host.runtime.cached?.(b).catch(() => undefined);
    if (known && !this.catalogs.has(b)) this.catalogs.set(b, known);
    if (known || !strict) return this.syncPickers();
    if (this.chat.starting) {
      await this.chat.starting.catch(() => {});
      if (this.chat.session?.backend === b) return this.syncPickers();
    }
    const source = JSON.stringify(this.host.getSettings().customAgent);
    try {
      const catalog = await this.host.runtime.catalog(b);
      if (b !== "custom" || source === JSON.stringify(this.host.getSettings().customAgent)) this.catalogs.set(b, catalog);
    } catch (e) {
      if (strict) throw e;
    }
    this.syncPickers();
  }

  /** The composer's agent switch: new chats use `id`, and a chat with messages is replaced by a new one. */
  private async switchAgent(id: BackendId): Promise<void> {
    if (id === this.host.getSettings().backend) return;
    await this.host.setSettings({ backend: id });
    if (this.chat.tr.messages.length) await this.newChat();
    this.onSettings();
  }

  /** A choice from the pickers; the model "" is the agent's own default (the saved choice is cleared). */
  private async pick(kind: "model" | "effort" | "mode" | "fast", id: string): Promise<void> {
    if (kind === "fast") {
      const chat = this.chat;
      try {
        const live = await chat.ensureSession();
        if (chat !== this.chat) return;
        if (live.backend !== "codex" || this.host.getSettings().auth.codex !== "subscription" || this.codexUsesApiKey() || live.currentFast?.() === undefined || !live.setFast) throw new Error(t("pick.fastMissing"));
        await live.setFast(id === "on");
        await this.host.setSettings({ codexFast: id === "on" });
      } catch (e) { if (chat === this.chat) this.warn(errMessage(e)); }
      this.syncPickers();
      return;
    }
    try { await this.chat.pick(kind, id, kind === "model" && !id ? this.choices().defaultModel : id); } catch (e) { this.warn(t(kind === "model" ? "chat.switchModelFailed" : kind === "effort" ? "chat.switchEffortFailed" : "chat.switchModeFailed", { error: errMessage(e) })); }
    this.syncPickers();
  }

  /** The chat settings that this layer applies (the host applies the context ones). */
  private applyBehavior(): void {
    const s = this.host.getSettings();
    this.composer.setEnterToSend(s.enterToSend);
    this.feed.setZoom(s.appearance.chatZoom);
    this.feed.setOptions({ showThinking: s.showThinking, expandTools: s.expandTools, showUsage: s.showUsage });
  }

  // ───────────────────────────── the chat ─────────────────────────────

  /** Keep a slow PDF read with the draft where it began, even across a tab change. */
  private async attach(read: (existing: ContextChip[]) => Promise<ContextChip[]>): Promise<number> {
    const chips = this.chips;
    if (chips.reading) { chips.attachmentError = t("attach.failed"); return 0; }
    chips.reading = true;
    const previous = chips.attachmentError;
    chips.attachmentError = "";
    this.refreshChips();
    try {
      const added = await read(chips.current());
      if (!added.length) chips.attachmentError ||= previous;
      // Only Zotero sources dropped from the library or reader stay pinned.
      for (const c of added) chips.add(c, c.kind !== "image" && c.kind !== "file");
      return this.chips === chips ? added.length : 0;
    } catch (e) {
      chips.attachmentError = errMessage(e) || t("attach.failed");
      return 0;
    } finally {
      chips.reading = false;
      if (chips === this.chips && this.app.isConnected) this.refreshChips();
    }
  }

  /** Chips already shown in a sent message are left out: they still reach the agent, as a one-line reminder. */
  private refreshChips(): void {
    if (this.chat) this.composer.setChips(this.chips.current().filter(c => !this.chat.isShown(c)), this.chips.reading, this.chips.attachmentError);
  }

  private paintEmpty(): void {
    const s = this.host.getSettings();
    const first = this.health.first();
    const handlers = { recheck: () => void this.health.refresh(), openStatus: () => this.show("status"), openSettings: () => this.show("settings") };
    const card = () => (first ? setupCard(first, Math.max(0, this.health.failing.length - 1), handlers) : null);
    // A repaint (health, settings) keeps a keyboard user on the pinned row they were on.
    const slot = (this.root.activeElement as HTMLElement | null)?.closest?.(".pin")?.getAttribute("data-slot");
    this.feed.setEmpty(h("div.emptywrap", null, card(),
      emptyState({ pins: pinned(s), ready: !this.health.blockReason(), run: (n) => this.runPinned(n), edit: () => this.show("settings", "#skills") })));
    if (slot) (this.root.querySelector(`.pin[data-slot="${slot}"]`) as HTMLElement | null)?.focus();
    // Mid-conversation only a problem that stops chatting gets a card, above the composer.
    const mid = this.chat.tr.messages.length > 0 && first && (BLOCKING.has(first.id) || first.id === "backend");
    setKids(this.setupSlot, mid ? card() : null);
  }

  private async steer(text: string): Promise<void> {
    if (this.chips.reading || this.chips.attachmentError) return;
    const chat = this.chat;
    const id = chat.saved?.id;
    if (!id || !chat.canSteer || chat.steering) return;
    if (this.chips.current().some(c => !c.auto && !chat.isShown(c))) {
      this.warn(t("chat.steerTextOnly"));
      return;
    }
    // Keep the draft until the bridge accepts it. A different tab or a new edit
    // can own the composer by then.
    const draft = this.composer.ta.value;
    if (!await chat.steer(text)) return;
    if (this.chat.saved?.id === id) {
      if (this.composer.ta.value === draft) this.composer.clearDraft();
      if (this.host.getSettings().scrollOnSend) this.feed.toBottom(false);
    } else {
      const saved = this.tabs.find(x => x.session?.id === id) ?? this.closedDrafts.get(id);
      if (saved?.draft === draft) saved.draft = undefined;
    }
  }

  private send(text: string, fromDraft = true): void {
    if (this.chips.reading || this.chips.attachmentError) return;
    if (this.health.blockReason()) { this.show("status"); return; }
    if (this.chat.busy) return;
    const used = this.chips.current();
    if (this.chat.session?.supportsImages === false && used.some(c => c.kind === "image")) {
      this.warn(t("side.noImages"));
      return;
    }
    if (fromDraft) this.composer.clearDraft();
    this.chips.clearAdded();
    this.refreshChips();
    void this.chat.send(text, used);
    this.render();
    // Off: a reader asking from higher up keeps their place — and the follow state machine (follow.ts) keeps
    // holding it while the answer streams, since they already let go by scrolling up.
    if (this.host.getSettings().scrollOnSend) this.feed.toBottom(false);
  }

  /** A pinned item (the empty state's list, or its shortcut): a prompt sends its text, a skill runs on what is open. */
  private runPinned(slot: number): void {
    if (this.app.querySelector(".rewind")) return;
    const p = pinned(this.host.getSettings()).find((x) => x.slot === slot);
    if (p) void (p.kind === "prompt" ? this.runText(p.prompt.text) : this.runSkill(p.name));
  }

  private runText(text: string): void {
    this.show("chat");
    if (this.view === "welcome") return;
    if (this.chat.busy || this.health.blockReason()) { this.composer.setText(text); this.composer.focus(); return; }
    this.send(text, false);
  }

  /** A pinned skill runs on what is open, as `/name` would. */
  private async runSkill(name: string): Promise<void> {
    const chat = this.chat;
    const skills = await this.host.skills.list().catch(() => []);
    if (chat !== this.chat) return;
    if (!skills.some((k) => k.name === name)) { this.show("chat"); this.warn(t("chat.skillGone", { name })); return; }
    this.runText(`/${name}`);
  }

  /** What the `/` menu lists: skills and prompts that are on, and Summarise now where the agent has a verified /compact. */
  private async slashItems(): Promise<SlashItem[]> {
    const s = this.host.getSettings();
    const items: SlashItem[] = enabledSkills(s, await this.host.skills.list()).map((k) => ({ group: "Skills", id: k.name, label: `/${k.name}`, detail: k.description, insert: `/${k.name} ` }));
    for (const p of s.prompts) if (!p.off && (p.title || p.text)) items.push({ group: "Prompts", id: p.id, label: p.title || clip(p.text, 60), detail: p.title ? p.text : "", insert: p.text });
    if (this.chat.tr.messages.length && this.chat.session?.canCompact && !this.chat.busy) items.push({ group: "Agent", id: "compact", label: t("ring.compact"), detail: t("slash.compactDetail"), run: () => void this.chat.compact() });
    return items;
  }

  /** `/name rest` for a skill that is on: the skill is put in the agent's folder and the agent is told to read and follow it. */
  private async expand(text: string, cwd: string): Promise<string> {
    const inv = parseInvocation(text);
    if (!inv || this.host.getSettings().skills?.[inv.name]?.off) return text;
    if (!(await this.host.skills.list().catch(() => [])).some((k) => k.name === inv.name)) return text;
    const path = await this.host.skills.use(inv.name, cwd).catch(() => skillPath(inv.name));
    return invocationText(inv.name, inv.rest, path);
  }

  /** Batch renders: one per frame (a timer too, since a hidden window never gets a frame). */
  private scheduleRender(): void {
    if (this.pendingRender) return;
    this.pendingRender = true;
    const run = () => { if (this.pendingRender) { this.pendingRender = false; this.render(); } };
    env.win.requestAnimationFrame(run);
    env.win.setTimeout(run, 120);
  }

  private render(): void {
    const c = this.chat;
    const empty = c.tr.messages.length === 0;
    if (this.emptyShown !== empty) { this.emptyShown = empty; this.paintEmpty(); }
    this.selected.session = c.saved ?? undefined;
    if (!this.titleInput) this.tabBar.update(this.tabs, this.selected);
    this.feed.update(c.tr, !c.busy);
    this.composer.setBusy(c.busy, c.canSteer, c.steering);
    this.composer.setContextFill(contextFill(c.tr));
    this.feed.setPending(c.sending && c.tr.running === null ? (c.compacting ? t("work.summarising") : c.starting ? t("work.starting", { agent: BACKEND_LABEL[c.backend] }) : t("work.sending")) : null);
  }

  private dispose(): void {
    for (const w of this.viewers) if (!w.closed) w.close();
    this.viewers.clear();
    void this.conversations.dispose();
    this.tabBar.dispose();
    for (const d of this.disposers.splice(0)) { try { d(); } catch { /* ignore */ } }
    this.composer.dispose();
    this.pendingRender = false;
    clear(this.root);
  }
}
