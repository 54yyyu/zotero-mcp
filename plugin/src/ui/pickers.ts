// The composer's two pickers. The model button shows the model and, softly, the effort level; it opens one dropdown
// right above itself: the agent (one row naming it; it opens the list of agents, each with its status), that agent's models (model-list.ts:
// a short catalog folds under "More models", a long one has a search field), and an effort slider. The mode button opens
// the permission modes. An empty list hides its part (pi has no modes, some backends no effort).
import type { BackendId, ModeOption, ModelOption } from "../types.ts";
import { env, errMessage, h, icon, setKids } from "./dom.ts";
import { LIMIT, agentGroups, arrange, countLabel, search, shortName, withHeadings, type Row } from "./model-list.ts";
import { t } from "../i18n.ts";

export interface AgentChoice { id: BackendId; label: string; available?: boolean | undefined; reason?: string | undefined }
export interface Choices {
  /** null means Codex on subscription, but this model has not advertised Fast. */
  fast?: boolean | null;
  backend: BackendId;
  agents: AgentChoice[];
  models: ModelOption[]; model?: string | undefined;
  /** The model the agent uses with no choice saved, marked Default; choosing it clears the choice. */
  defaultModel?: string | undefined;
  efforts: ModeOption[]; effort?: string | undefined;
  /** The agent's own default level (its catalog's), marked Recommended. */
  defaultEffort?: string | undefined;
  modes: ModeOption[]; mode?: string | undefined;
}
export type PickKind = "model" | "effort" | "mode" | "fast";

interface PickerOpts {
  /** The backend's choices; may start the agent or wait for its catalog. */
  load(): Promise<Choices>;
  pick(kind: PickKind, id: string): void;
  /** New chats use this agent from now on; the current chat is replaced by a new one if it has messages. */
  switchAgent(id: BackendId): Promise<void>;
  /** The chat has messages, so switching the agent asks first. */
  hasMessages(): boolean;
  checkSetup(): void;
}

/** A row that folds a part open: chevron, label, count. */
const more = (label: string, n: number, run: () => void, attrs: Record<string, string> = {}) => h("button.menu__item.mdd__more", { type: "button", role: "menuitem", dataset: { stop: "" }, onclick: run, ...attrs },
  attrs["aria-expanded"] ? h("span.mdd__chev", null, icon("chevDown")) : null, h("span.menu__tx", null, h("span.menu__t", null, label)), h("span.mdd__n", null, String(n)));
const nameOf = (list: { id: string; name: string }[], id: string | undefined, fallback: string) => list.find((x) => x.id === id)?.name ?? (id || fallback);

export class Pickers {
  readonly buttons: { model: HTMLButtonElement; mode: HTMLButtonElement };
  private host: HTMLElement;
  private opts: PickerOpts;
  private choices: Choices = { backend: "claude-code", agents: [], models: [], efforts: [], modes: [] };
  private menu: HTMLElement | null = null;
  private anchor: HTMLElement | null = null;
  /** The open dropdown's parts: the agent row and its list, a line for a question or a reason, the models and effort. */
  private agentsEl: HTMLElement | null = null;
  private noteEl: HTMLElement | null = null;
  private bodyEl: HTMLElement | null = null;
  /** A long model list's search field, and how to set its query (the list repaints). */
  private query: { input: HTMLInputElement; set(q: string): void } | null = null;
  /** Lands an effort chosen with the keys when the dropdown closes before the pause. */
  private flush: (() => void) | null = null;
  private gen = 0;
  /** The agent list is open (the models hide meanwhile); its fold of agents not set up is open. */
  private listing = false;
  private offOpen = false;

  constructor(host: HTMLElement, opts: PickerOpts) {
    this.host = host;
    this.opts = opts;
    this.buttons = {
      model: h("button.pick.pick--model", { type: "button", "aria-haspopup": "dialog", "aria-expanded": "false", title: t("pick.modelTitle"), onclick: () => void this.openModel() }) as HTMLButtonElement,
      mode: h("button.pick.pick--mode", { type: "button", "aria-haspopup": "menu", "aria-expanded": "false", title: t("pick.modeTitle"), onclick: () => void this.openMode() }) as HTMLButtonElement,
    };
    this.set(this.choices);
  }

  /** Show these values (and the agents' status in an open dropdown). */
  set(c: Choices): void {
    this.choices = c;
    const cur = c.models.find((m) => m.id === c.model);
    const model = cur ? shortName(cur) : c.model || t("pick.defaultModel");
    const effort = c.efforts.length && c.effort ? nameOf(c.efforts, c.effort, "") : "";
    const mode = nameOf(c.modes, c.mode, t("pick.mode"));
    setKids(this.buttons.model, h("span.pick__t", null, model), effort ? h("span.pick__e", null, effort) : null, c.fast ? icon("bolt") : null, icon("chevDown", "pick__chev"));
    setKids(this.buttons.mode, icon("shield"), h("span.pick__t", null, mode));
    this.buttons.mode.hidden = c.modes.length === 0;
    this.buttons.mode.className = `pick pick--mode pick--m-${c.mode ?? "default"}`;
    this.buttons.model.setAttribute("aria-label", effort ? t("pick.modelLabelEffort", { model, effort }) : t("pick.modelLabel", { model }));
    if (c.fast) this.buttons.model.setAttribute("aria-label", this.buttons.model.getAttribute("aria-label") + ", Fast");
    this.buttons.model.title = t("pick.modelTitle") + (c.fast ? " · Fast" : "");
    this.buttons.mode.setAttribute("aria-label", t("pick.modeLabel", { mode }));
    if (this.agentsEl) this.paintAgents();
  }

  get isOpen(): boolean { return this.menu !== null; }

  /** True when the event path is inside the open menu or its button (an outside press closes it). */
  inside(path: EventTarget[]): boolean {
    return !!this.menu && (path.includes(this.menu) || (!!this.anchor && path.includes(this.anchor)));
  }

  close(): void {
    this.flush?.();
    this.flush = null;
    this.menu?.remove();
    this.menu = this.anchor = this.agentsEl = this.noteEl = this.bodyEl = this.query = null;
    this.listing = this.offOpen = false;
    this.gen++;
    for (const b of Object.values(this.buttons)) b.setAttribute("aria-expanded", "false");
  }

  /** A menu above `anchor`, or null when `anchor`'s own menu was open (the press closed it). */
  private mount(anchor: HTMLElement, sel: string, attrs: Record<string, string>): HTMLElement | null {
    if (this.menu && this.anchor === anchor) { this.close(); anchor.focus(); return null; }
    this.close();
    this.anchor = anchor;
    anchor.setAttribute("aria-expanded", "true");
    this.menu = h(sel, attrs);
    this.host.appendChild(this.menu);
    return this.menu;
  }

  /** The menu opens straight above its own button, like a dropdown; it grows upward and never past the top. */
  private place(): void {
    const { menu, anchor } = this;
    if (!menu || !anchor) return;
    menu.style.bottom = `${this.host.offsetHeight - anchor.offsetTop + 4}px`;
    const max = `${Math.max(120, Math.min(440, anchor.getBoundingClientRect().top - 12))}px`;
    menu.style.maxHeight = max;
    // A searchable list takes the full height, so the field never moves while the matches change under it.
    menu.style.height = this.query ? max : "";
    if (anchor === this.buttons.model) menu.style.left = `${Math.max(0, Math.min(anchor.offsetLeft, this.host.clientWidth - menu.offsetWidth))}px`;
  }

  private focused(): HTMLElement | null { return (this.host.getRootNode() as ShadowRoot).activeElement as HTMLElement | null; }

  // ───────────────────────────── agent, model and effort ─────────────────────────────

  private async openModel(): Promise<void> {
    const menu = this.mount(this.buttons.model, "div.menu.mdd", { role: "dialog", "aria-label": t("pick.modelTitle") });
    if (!menu) return;
    this.agentsEl = h("div.mdd__ag");
    this.noteEl = h("div.mdd__note", { hidden: true, role: "status" });
    this.bodyEl = h("div.mdd__body");
    // The Agent row goes last, next to the button: the dropdown grows upward, so opening the list never moves the row.
    menu.append(this.bodyEl, this.agentsEl);
    menu.addEventListener("keydown", (e) => this.keyModel(e as KeyboardEvent));
    this.paintAgents();
    await this.fill(true);
  }

  /**
   * The Agent row (the current one, its status, a chevron) and, opened, every agent in place of the models: ready ones,
   * custom ones, then a fold of those not set up (choosing one says why, with Check setup).
   */
  private paintAgents(): void {
    const el = this.agentsEl;
    if (!el) return;
    const c = this.choices;
    const f = this.focused();
    const had = f && el.contains(f) ? f.dataset.id : undefined;
    const g = agentGroups(c.agents, c.backend);
    const cur = c.agents.find((a) => a.id === c.backend);
    const st = (a?: AgentChoice) => (a?.available === undefined ? "" : a.available ? "ok" : "bad");
    const status = (a?: AgentChoice) => (a?.available === undefined ? "" : t(a.available ? "welcome.ready" : "welcome.notSetUp"));
    const tip = (a: AgentChoice) => (a.available === false ? t("health.notReady", { agent: a.label, reason: a.reason ?? t("health.notFound") }) : a.label);
    // A status in words where it matters (not set up); "Ready" is there for screen readers only.
    const stat = (a?: AgentChoice) => h(a?.available === false ? "span.mdd__st" : "span.sr", null, status(a));
    const dot = () => h("span.mdd__dot", { "aria-hidden": "true" });
    const item = (a: AgentChoice) => {
      const on = a.id === c.backend;
      return h("button.menu__item.mdd__agent", {
        type: "button", role: "radio", "aria-checked": String(on), tabindex: on ? "0" : "-1", title: tip(a),
        dataset: { id: a.id, state: st(a), stop: "" },
        onclick: () => this.chooseAgent(a),
      }, h("span.menu__check", null, on ? icon("check") : null), dot(), h("span.mdd__an", null, a.label), g.off.includes(a) ? h("span.sr", null, status(a)) : stat(a));
    };
    // The fold opens in place (no repaint, so the list keeps its scroll) and scrolls only as far as its first agent.
    const off = h("div", { id: "zmc-off", role: "radiogroup", "aria-label": t("welcome.notSetUp"), hidden: !this.offOpen }, g.off.map(item));
    const fold: HTMLElement = more(t("welcome.notSetUp"), g.off.length, () => {
      off.hidden = !(this.offOpen = !this.offOpen);
      fold.setAttribute("aria-expanded", String(this.offOpen));
      this.place();
      if (this.offOpen) off.firstElementChild?.scrollIntoView?.({ block: "nearest" });
    }, { role: "button", "aria-expanded": String(this.offOpen), "aria-controls": "zmc-off", "data-id": ":off" });
    const open = this.listing;
    if (this.bodyEl) this.bodyEl.hidden = open;
    el.classList.toggle("mdd__ag--open", open);
    // Top to bottom: the open list, a question or a reason, the row.
    setKids(el,
      open ? h("div.mdd__alist", { id: "zmc-agents" },
        h("div", { role: "radiogroup", "aria-label": t("common.agent") }, g.builtin.map(item), g.heading ? h("div.mdd__h", null, t("pick.customAgents")) : null, g.custom.map(item)),
        g.off.length ? [fold, off] : null) : null,
      this.noteEl,
      h("button.mdd__cur", { type: "button", "aria-expanded": String(open), "aria-controls": "zmc-agents", title: cur && tip(cur), dataset: { id: ":row", state: st(cur), stop: "" }, onclick: () => this.expand(!this.listing) },
        h("span.mdd__el", null, t("common.agent")), dot(), h("span.mdd__an", null, cur?.label ?? c.backend), stat(cur), h("span.mdd__chev", null, icon("chevDown"))));
    if (had) (el.querySelector(`[data-id="${had}"]`) as HTMLElement | null)?.focus();
  }

  /** Open or close the agent list; the focus goes to the current agent, or back to the row. */
  private expand(open: boolean): void {
    this.listing = open;
    this.offOpen &&= open;
    this.paintAgents();
    this.place();
    this.focusAgent(open ? this.choices.backend : ":row");
    // A long list opens on the current agent, never scrolled away from it.
    if (open) this.agentsEl?.querySelector('.mdd__agent[aria-checked="true"]')?.scrollIntoView?.({ block: "nearest" });
  }

  /** A question or a reason under the agents, with its buttons; null clears it. */
  private note(text: string | null, actions: [string, () => void, boolean?][] = []): void {
    const el = this.noteEl;
    if (!el) return;
    el.hidden = !text;
    setKids(el, text ? [h("span.mdd__q", null, text), h("span.mdd__acts", null, actions.map(([label, run, solid]) =>
      h(`button.btn.btn--sm${solid ? ".btn--solid" : ".btn--quiet"}`, { type: "button", dataset: { stop: "" }, onclick: run }, label)))] : null);
    this.place();
    if (actions.length) (el.querySelector("button") as HTMLElement | null)?.focus();
  }

  /** The agent's row in the open list, else the Agent row. */
  private focusAgent(id: string): void { ((this.agentsEl?.querySelector(`[data-id="${id}"]`) ?? this.agentsEl?.lastChild) as HTMLElement | null)?.focus(); }

  /** Another agent: at once on an empty chat; a chat with messages is never cut without asking. */
  private chooseAgent(a: AgentChoice): void {
    if (a.id === this.choices.backend) { this.note(null); this.expand(false); return; }
    if (a.available === false) {
      this.note(t("settings.agent.notReady", { agent: a.label, reason: a.reason ?? t("health.notFound") }), [[t("common.checkSetup"), () => { this.close(); this.opts.checkSetup(); }]]);
      return;
    }
    if (!this.opts.hasMessages()) { void this.switchTo(a.id); return; }
    this.note(t("pick.switchAsk", { agent: a.label }), [
      [t("pick.startNew"), () => void this.switchTo(a.id), true],
      [t("common.cancel"), () => { this.note(null); this.focusAgent(this.choices.backend); }],
    ]);
  }

  private async switchTo(id: BackendId): Promise<void> {
    const menu = this.menu;
    this.note(null);
    this.listing = this.offOpen = false; // back to the one row; the new agent's models load below it
    this.set({ ...this.choices, backend: id });
    this.focusAgent(id);
    if (this.bodyEl) setKids(this.bodyEl, h("div.menu__note", null, t("common.loading")));
    try {
      await this.opts.switchAgent(id);
    } catch (e) {
      if (this.menu === menu && this.bodyEl) setKids(this.bodyEl, h("div.menu__note.menu__note--bad", null, t("pick.switchFailed", { error: errMessage(e) })));
      return;
    }
    if (this.menu !== menu) return;
    await this.fill(false);
    this.focusAgent(id); // a new chat moved the focus to the message box
  }

  /** The models and effort of the chosen agent: Loading, then the lists, or what went wrong and a way to look. */
  private async fill(focusCurrent: boolean): Promise<void> {
    const { menu, bodyEl: body } = this;
    if (!menu || !body) return;
    const gen = ++this.gen;
    this.flush?.();
    this.flush = null;
    this.query = null;
    setKids(body, h("div.menu__note", null, t("common.loading")));
    this.place();
    if (focusCurrent) this.focusAgent(this.choices.backend);
    let c: Choices;
    try {
      c = await this.opts.load();
    } catch (e) {
      if (gen !== this.gen) return;
      setKids(body, h("div.menu__note.menu__note--bad", null, t("pick.loadFailed", { error: errMessage(e) })),
        h("button.menu__item", { type: "button", dataset: { stop: "" }, onclick: () => { this.close(); this.opts.checkSetup(); } }, t("common.checkSetup")));
      this.place();
      return;
    }
    if (gen !== this.gen) return;
    this.set(c);
    setKids(body, c.fast === undefined ? null : this.speed(c.fast), this.models(c), c.efforts.length ? this.effort(c) : null,
      !c.models.length && !c.efforts.length ? h("div.menu__note", null, t("pick.noChoice")) : null);
    this.place();
    if (focusCurrent) (body.querySelector('[aria-checked="true"]') as HTMLElement | null)?.focus();
  }

  private speed(fast: boolean | null): HTMLElement {
    return h("button.menu__item", { type: "button", role: "switch", "aria-checked": String(fast === true), disabled: fast === null, dataset: { stop: "" },
      onclick: () => { this.close(); this.buttons.model.focus(); this.opts.pick("fast", fast ? "off" : "on"); } },
      icon("bolt"), h("span.menu__tx", null, h("span.menu__t", null, "Fast"),
        h("span.menu__d", null, t(fast === null ? "pick.fastMissing" : "pick.fastHint"))),
      fast ? icon("check") : null);
  }

  /** The models. Choosing the agent's default saves no choice (""), so the panel keeps following the agent. */
  private models(c: Choices): HTMLElement | null {
    if (!c.models.length) return null;
    const list = arrange(c.models, c.model, c.defaultModel);
    const choose = (m: ModelOption) => { this.close(); this.buttons.model.focus(); this.opts.pick("model", m.id === c.defaultModel ? "" : m.id); };
    const item = (r: Row) => h("button.menu__item", {
      type: "button", role: "menuitemradio", "aria-checked": String(r.m.id === c.model), dataset: { stop: "" }, ...(r.provider ? { title: r.m.id } : {}),
      onclick: () => choose(r.m),
    },
      h("span.menu__check", null, r.m.id === c.model ? icon("check") : null),
      h("span.menu__tx", null, h("span.menu__t", null, r.label), r.note ? h("span.menu__d", null, r.note) : null),
      r.m.id === c.defaultModel ? h("span.mdd__tag", null, t("common.default")) : null);
    const menu = h("div.mdd__models", { role: "menu", "aria-label": t("pick.models") });
    if (!list.long) {
      setKids(menu, list.rows.filter((r) => r.top).map(item));
      const rest = list.rows.filter((r) => !r.top);
      if (rest.length) {
        const extra = h("div.mdd__extra", { hidden: true }, rest.map(item));
        const btn: HTMLElement = more(t("pick.moreModels"), rest.length, () => {
          extra.hidden = !extra.hidden;
          btn.setAttribute("aria-expanded", String(!extra.hidden));
          this.place();
          if (!extra.hidden) extra.scrollIntoView?.({ block: "nearest" });
        }, { "aria-expanded": "false" });
        menu.append(btn, extra);
      }
      return h("div.mdd__mods", null, menu);
    }
    // A long list: a search field over one scrolling list, at most LIMIT rows drawn until "Show all".
    const input = h("input.mdd__qi", { type: "text", placeholder: t("pick.searchModels"), "aria-label": t("pick.searchModels"), autocomplete: "off", spellcheck: "false", dataset: { stop: "" } }) as HTMLInputElement;
    const count = h("span.mdd__qn", { "aria-live": "polite" });
    const clear = h("button.mdd__qx", { type: "button", title: t("pick.clearSearch"), "aria-label": t("pick.clearSearch"), hidden: true, onclick: () => { set(""); input.focus(); } }, icon("close"));
    let all = false;
    let found: Row[] = [];
    const paint = () => {
      const q = input.value.trim();
      found = search(list, q);
      const shown = all ? found : found.slice(0, LIMIT);
      setKids(menu, withHeadings(shown, list.grouped).map((x) => ("heading" in x ? h("div.mdd__h", { role: "presentation" }, x.heading) : item(x))),
        found.length > shown.length ? more(t("pick.showAll"), found.length - shown.length, () => {
          all = true;
          paint();
          (menu.querySelectorAll('[role="menuitemradio"]')[shown.length] as HTMLElement | undefined)?.focus();
        }) : null,
        found.length ? null : h("div.menu__note", null, t("pick.noMatch")));
      count.textContent = q && found.length ? countLabel(found.length) : "";
      clear.hidden = !input.value;
      menu.scrollTop = 0;
    };
    const set = (q: string) => { input.value = q; all = false; paint(); };
    input.addEventListener("input", () => { all = false; paint(); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && input.value.trim() && found[0]) { e.preventDefault(); choose(found[0].m); }
    });
    this.query = { input, set };
    paint();
    return h("div.mdd__mods.mdd__mods--long", null, h("label.mdd__search", null, icon("search"), input, count, clear), menu);
  }

  /**
   * The effort levels as a stepped slider (after Claude's): drag, click a stop, or Left and Right; the level is named on
   * the right. A change is applied when the pointer is released, or a moment after the last key press.
   */
  private effort(c: Choices): HTMLElement {
    const levels = c.efforts;
    const n = levels.length;
    const idx = (id: string | undefined) => levels.findIndex((l) => l.id === id);
    let at = Math.max(0, idx(c.effort) >= 0 ? idx(c.effort) : idx(c.defaultEffort));
    let applied = at;
    let timer = 0;
    const cur = h("span.eff__cur");
    const desc = h("div.eff__desc");
    const fill = h("span.eff__fill");
    const stops = levels.map((l) => h(`span.eff__stop${l.id === c.defaultEffort ? ".eff__stop--rec" : ""}`, { title: l.id === c.defaultEffort ? t("pick.recommendedName", { name: l.name }) : l.name }));
    const track = h("div.eff__track", { role: "slider", tabindex: "0", "aria-label": t("settings.effort"), "aria-valuemin": "0", "aria-valuemax": String(n - 1), style: `--n:${n}`, dataset: { stop: "" } }, h("span.eff__line"), fill, ...stops);
    const paint = () => {
      const l = levels[at];
      cur.textContent = l?.name ?? "";
      const rec = !!l && l.id === c.defaultEffort;
      setKids(desc, rec ? h("span.eff__rec", null, t("pick.recommended")) : null, l?.description ?? null);
      desc.hidden = !rec && !l?.description;
      track.setAttribute("aria-valuenow", String(at));
      track.setAttribute("aria-valuetext", rec ? t("pick.recommendedValue", { name: l?.name ?? "" }) : l?.name ?? "");
      fill.style.setProperty("--at", String(at));
      stops.forEach((s, i) => s.classList.toggle("eff__stop--on", i === at));
    };
    const apply = () => {
      env.win.clearTimeout(timer);
      timer = 0;
      if (at === applied) return;
      applied = at;
      this.opts.pick("effort", levels[at]!.id);
    };
    const move = (i: number) => { at = Math.max(0, Math.min(n - 1, i)); paint(); };
    const nearest = (x: number): number => {
      const r = track.getBoundingClientRect();
      const stop = stops[0]?.getBoundingClientRect().width || 20;
      return Math.round(((x - r.left - stop / 2) / Math.max(1, r.width - stop)) * (n - 1));
    };
    let dragging = false;
    track.addEventListener("pointerdown", (e) => {
      dragging = true;
      track.setPointerCapture?.(e.pointerId);
      move(nearest(e.clientX));
      track.focus({ preventScroll: true });
      e.preventDefault();
    });
    track.addEventListener("pointermove", (e) => { if (dragging) move(nearest(e.clientX)); });
    const release = () => { if (dragging) { dragging = false; apply(); } };
    track.addEventListener("pointerup", release);
    track.addEventListener("pointercancel", release);
    // Left and Right step (Up and Down move through the dropdown); Enter applies and closes.
    track.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (step || e.key === "Home" || e.key === "End") {
        e.preventDefault();
        e.stopPropagation();
        move(step ? at + step : e.key === "Home" ? 0 : n - 1);
        env.win.clearTimeout(timer);
        timer = env.win.setTimeout(apply, 250);
      } else if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        apply();
        this.close();
        this.buttons.model.focus();
      }
    });
    this.flush = apply;
    paint();
    return h("div.mdd__eff", { role: "group", "aria-label": t("settings.effort") }, h("span.mdd__el", null, t("settings.effort")), track, cur, desc);
  }

  private keyModel(e: KeyboardEvent): void {
    const active = this.focused();
    const q = this.query;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      // Esc closes the agent list first, then clears a search, then closes.
      if (this.listing) { this.expand(false); return; }
      if (q?.input.value) { q.set(""); q.input.focus(); return; }
      this.close();
      this.buttons.model.focus();
      return;
    }
    // Typing anywhere in a searchable dropdown searches ("/" just goes to the field); Space still presses a button.
    if (q && active !== q.input && e.key.length === 1 && e.key !== " " && !e.ctrlKey && !e.metaKey && !e.altKey && !active?.classList.contains("eff__track")) {
      e.preventDefault();
      q.input.focus();
      if (e.key !== "/") q.set(q.input.value + e.key);
      return;
    }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    // Up and Down walk every stop, each agent of an open list included (one Tab stop: the current agent).
    const stops = [...(this.menu?.querySelectorAll("[data-stop]") ?? [])].filter((x) => ((x as HTMLElement).tabIndex >= 0 || x.closest(".mdd__alist")) && x.getClientRects().length > 0) as HTMLElement[];
    const k = stops.indexOf(active as HTMLElement);
    stops[k < 0 ? 0 : (k + (e.key === "ArrowDown" ? 1 : stops.length - 1)) % stops.length]?.focus();
  }

  // ───────────────────────────── permission mode ─────────────────────────────

  private async openMode(): Promise<void> {
    const anchor = this.buttons.mode;
    const menu = this.mount(anchor, "div.menu.menu--mode", { role: "menu", "aria-label": t("settings.permissionMode") });
    if (!menu) return;
    menu.addEventListener("keydown", (e) => this.keyMode(e as KeyboardEvent));
    setKids(menu, h("div.menu__note", null, t("common.loading")));
    this.place();
    let c: Choices;
    try {
      c = await this.opts.load();
    } catch (e) {
      if (this.menu !== menu) return;
      setKids(menu, h("div.menu__note.menu__note--bad", null, t("pick.loadFailed", { error: errMessage(e) })),
        h("button.menu__item", { type: "button", onclick: () => { this.close(); this.opts.checkSetup(); } }, t("common.checkSetup")));
      return;
    }
    if (this.menu !== menu) return;
    this.set(c);
    if (!c.modes.length) { setKids(menu, h("div.menu__note", null, t("pick.noChoice"))); return; }
    setKids(menu, c.modes.map((o) => h("button.menu__item", {
      type: "button", role: "menuitemradio", "aria-checked": String(o.id === c.mode),
      onclick: () => { this.close(); anchor.focus(); this.opts.pick("mode", o.id); },
    },
      h("span.menu__check", null, o.id === c.mode ? icon("check") : null),
      h("span.menu__tx", null, h("span.menu__t", null, o.name), o.description ? h("span.menu__d", null, o.description) : null))));
    this.place();
    ((menu.querySelector('[aria-checked="true"]') ?? menu.querySelector("button")) as HTMLElement | null)?.focus();
  }

  private keyMode(e: KeyboardEvent): void {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); this.close(); this.buttons.mode.focus(); return; }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = [...(this.menu?.querySelectorAll("button") ?? [])] as HTMLElement[];
    const k = items.indexOf(this.focused() as HTMLElement);
    items[k < 0 ? 0 : (k + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length]?.focus();
  }
}
