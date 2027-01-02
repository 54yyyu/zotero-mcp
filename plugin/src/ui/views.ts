// The panel's other screens: the empty state, history, settings, and the doctor/status view.
// Each is a plain function returning an element and a `refresh` where it has data to reload.
import type { BackendId, DoctorCheck, PanelHost, SavedSession } from "../types.ts";
import type { Chat } from "./chat.ts";
import { paperKeys, readHistoryInfo } from "./history-info.ts";
import { cleanTitle, copyText, dayGroup, env, errMessage, h, icon, isMac, relTime, setKids, slotLabel, svg } from "./dom.ts";
import { shortPath } from "./settings-model.ts";
import { skillLabel } from "./skills-model.ts";
import { t } from "../i18n.ts";
import type { Key } from "../i18n.ts";
import type { Pinned } from "./skills-model.ts";

// Product names stay as they are; "Custom" is a word, so it is looked up each time it is drawn.
export const BACKEND_LABEL: Record<BackendId, string> = { "claude-code": "Claude Code", codex: "Codex", antigravity: "Antigravity", pi: "pi", opencode: "OpenCode", get custom() { return t("agent.custom.tab"); } };
export const BACKENDS: BackendId[] = ["claude-code", "codex", "antigravity", "pi", "opencode", "custom"];

/**
 * The logo (assets/logo.svg): a hollow square chat box with a small tail, and a red Z in it (--brand: the accent setting never recolours it). It follows the theme. The parts
 * carry classes so the welcome can animate them (styles-welcome.ts: the lines draw in, the Z breathes while the check runs and
 * bursts when it is done); the small dots only show in the burst.
 */
export const mark = (hero = false): HTMLElement => h(`div.mark${hero ? ".mark--hero" : ""}`, null, svg("svg", { viewBox: "-16 -22 160 160", "aria-hidden": "true" },
  svg("path", { class: "mk-b", d: "M40 12H88a26 26 0 0 1 26 26V78a26 26 0 0 1-26 26H62L38 118V104H40a26 26 0 0 1-26-26V38a26 26 0 0 1 26-26Z", fill: "none", stroke: "var(--ink)", "stroke-width": "5.5", "stroke-linejoin": "round", "stroke-linecap": "round", pathLength: "1" }),
  ...[[67, 28], [28, 67], [-28, 67], [-67, 28], [-67, -28], [-28, -67], [28, -67], [67, -28]].map(([dx, dy]) => svg("circle", { class: "mk-p", cx: "64", cy: "58", r: "3", fill: "var(--brand)", style: `--dx:${dx}px;--dy:${dy}px` })),
  svg("g", { class: "mk-t" }, svg("path", { class: "mk-s", d: "M47 39H81L47 77H81", fill: "none", stroke: "var(--brand)", "stroke-width": "8", "stroke-linejoin": "round", "stroke-linecap": "round", pathLength: "1" }))));

// ───────────────────────────── problems (the unavailable states) ─────────────────────────────

const PROBLEM: Record<DoctorCheck["id"], [Key, Key]> = {
  "zotero-api": ["problem.zoteroApi.title", "problem.zoteroApi.help"],
  "write-access": ["problem.writeAccess.title", "problem.writeAccess.help"],
  cli: ["problem.cli.title", "problem.cli.help"],
  node: ["problem.node.title", "problem.node.help"],
  backend: ["problem.backend.title", "problem.backend.help"],
};
export const problem = (id: DoctorCheck["id"]): { title: string; help: string } => ({ title: t(PROBLEM[id][0]), help: t(PROBLEM[id][1]) });

/** The button that runs a check's fix, streaming its output into `log`; `after` runs when it ends. */
export function fixButton(check: DoctorCheck, cls: string, log: HTMLElement, after: () => void): HTMLButtonElement | null {
  const fix = check.fix;
  if (!fix) return null;
  const btn = h(`button.btn.btn--sm${cls}`, { type: "button" }, fix.label) as HTMLButtonElement;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = t("common.working");
    log.hidden = false;
    log.textContent = "";
    try {
      for await (const chunk of fix.run()) { log.textContent += chunk; log.scrollTop = log.scrollHeight; }
    } catch (e) {
      log.textContent += `\n${errMessage(e)}`;
    }
    btn.disabled = false;
    btn.textContent = fix.label;
    after();
  });
  return btn;
}

/** A card for the check that blocks the most (the empty state shows one; the rest are in Status). */
export function setupCard(check: DoctorCheck, more: number, handlers: { recheck(): void; openStatus(): void; openSettings(): void }): HTMLElement {
  const p = problem(check.id);
  const log = h("pre.fixlog", { hidden: true, "aria-live": "polite" });
  const fixBtn = fixButton(check, ".btn--solid", log, handlers.recheck);
  return h("div.setup", { role: "region", "aria-label": t("setup.region") },
    h("div.setup__head", null, h("span.setup__i", null, icon("warn")), h("div.setup__tx", null,
      h("div.setup__t", null, p.title),
      check.detail ? h("div.setup__d", null, check.detail) : null)),
    h("p.setup__help", null, p.help),
    log,
    h("div.setup__acts", null,
      fixBtn,
      check.id === "backend" ? h("button.btn.btn--sm", { type: "button", onclick: handlers.openSettings }, t("common.openSettings")) : null,
      h("button.btn.btn--sm.btn--quiet", { type: "button", onclick: handlers.recheck }, t("common.recheck")),
      more > 0 ? h("button.btn.btn--sm.btn--quiet", { type: "button", onclick: handlers.openStatus }, t("setup.more", { n: more })) : null));
}

// ───────────────────────────── empty state ─────────────────────────────

/** The intro, then the pinned skills and prompts (slot order) as one list; it goes with the empty state when the chat has messages. */
export function emptyState(o: { pins: Pinned[]; ready: boolean; run(slot: number): void; edit(): void }): HTMLElement {
  const row = (p: Pinned) => {
    const label = p.kind === "prompt" ? p.prompt.title || p.prompt.text : skillLabel(p.name);
    return h("li", null, h("button.pin", {
      type: "button", disabled: o.ready ? null : true, dataset: { slot: String(p.slot) },
      title: p.kind === "prompt" ? (p.prompt.title ? `${p.prompt.title}\n${p.prompt.text}` : p.prompt.text) : t("empty.pinSkillTip", { label, name: p.name }),
      "aria-keyshortcuts": isMac() ? `Meta+Control+${p.slot}` : `Control+Alt+${p.slot}`,
      onclick: () => o.run(p.slot),
    }, h("span.pin__t", null, label), p.kind === "skill" ? h("span.pin__skill", null, icon("sparkle"), h("span.sr", null, t("empty.skill"))) : null, h("kbd.pin__k", null, slotLabel(p.slot))));
  };
  return h("div.empty", null,
    mark(),
    h("h2", null, t("empty.title")),
    h("p.empty__lead", null, t("empty.lead")),
    h("section.pins", { "aria-label": t("empty.startWith") },
      h("div.pins__head", null, h("h3.eyebrow", null, t("empty.startWith")), h("button.lnk", { type: "button", onclick: o.edit }, icon("pencil"), t("common.edit"))),
      o.pins.length
        ? h("ul.pins__list", null, o.pins.map(row))
        : h("p.pins__none", null, t("empty.noPins"))));
}

// ───────────────────────────── a view's frame ─────────────────────────────

export function frame(title: string, back: () => void, ...body: (HTMLElement | null)[]): HTMLElement {
  return h("div.vw", null,
    h("div.vw__head", null,
      h("button.iconbtn", { type: "button", "aria-label": t("frame.back"), title: t("frame.backTip"), onclick: back }, icon("back")),
      h("h2.vw__t", null, title)),
    h("div.vw__body", null, ...body));
}

// ───────────────────────────── history ─────────────────────────────

export function historyView(host: PanelHost, o: {
  current(): string | null; back(): void; resume(s: SavedSession): void;
  renamed(s: SavedSession): void;
  deleted(id: string): void; live(id: string): Chat | undefined;
}) {
  const list = h("div.hist__list");
  const paperList = h("div.hist__related");
  const noteButton = h("button.lnk.hist__open-note", { type: "button", hidden: true, title: t("note.show") },
    icon("note"), t("history.openNote")) as HTMLButtonElement;
  const noteError = h("div.vwerr", { hidden: true, role: "alert" });
  const paper = h("section.hist__paper", { hidden: true },
    h("div.hist__paper-head", null, h("h3.hist__heading", null, t("history.article")), noteButton), noteError, paperList);
  const bySession = new Map<string, Set<string>>();
  let reader: string[] = [];
  let loading = true;
  const q = h("input.input", { type: "search", placeholder: t("history.search"), "aria-label": t("history.search") }) as HTMLInputElement;
  let all: SavedSession[] | null = null;
  // The same session can appear in both sections. Only the selected row enters edit/confirm mode.
  type Row = { id: string; section: HTMLElement };
  let action: (Row & { kind: "rename" | "delete" }) | null = null;
  let renameDraft = "";
  let copied: Row | null = null;
  const rowError = h("div.vwerr", { hidden: true, role: "alert" });
  const showError = (message: string) => {
    rowError.textContent = message;
    rowError.hidden = false;
    paint();
    env.win.setTimeout(() => { rowError.hidden = true; }, 3500);
  };

  const copyCmd = async (s: SavedSession, section: HTMLElement, cmd: string) => {
    if (!(await copyText(cmd)) || action) return;
    const feedback = copied = { id: s.id, section };
    paint();
    env.win.setTimeout(() => {
      if (copied !== feedback) return;
      copied = null;
      if (!action) paint();
    }, 1800);
  };

  /** A rename typed in the row's edit: saved (and locked) through the host, both the row and the saved chat follow. */
  const doRename = async (s: SavedSession) => {
    if (action?.kind !== "rename" || action.id !== s.id) return;
    const v = cleanTitle(renameDraft);
    action = null;
    if (!v || v === s.title) { paint(); return; }
    let done: SavedSession | null = null;
    try {
      const live = o.live(s.id);
      if (live) await live.rename(v);
      else await host.renameSession(s.id, v);
      done = { ...s, title: v, titleLocked: true };
    }
    catch (e) {
      showError(t("history.renameFailed", { error: errMessage(e) }));
      return;
    }
    all = (all ?? []).map((x) => (x.id === done!.id ? done! : x));
    o.renamed(done);
    paint();
  };

  const skeleton = () => setKids(list, [0, 1, 2, 3].map(() => h("div.sk.sk--row")));
  const filtered = () => {
    const needle = q.value.trim().toLowerCase();
    return (all ?? []).filter(s => !needle || s.title.toLowerCase().includes(needle)).sort((a, b) => b.updatedAt - a.updatedAt);
  };
  const sessionRow = (s: SavedSession, section: HTMLElement): HTMLElement => {
    const editing = action?.id === s.id && action.section === section ? action.kind : null;
    const title = s.title || t("history.untitled");
    const isCur = o.current() === s.id;
    const activity = o.live(s.id)?.activity;
    const status = activity ? t(activity === "waiting" ? "history.waiting" : "history.running") : "";
    if (editing === "delete") {
      return h("div.hrow.hrow--confirm", { role: "group", "aria-label": t("history.deleteAsk", { title: s.title }) },
        h("span.hrow__q", null, t("history.deleteThis")),
        h("button.btn.btn--sm.btn--danger", { type: "button", onclick: () => void del(s) }, t("common.delete")),
        h("button.btn.btn--sm", { type: "button", onclick: () => { action = null; paint(); } }, t("common.cancel")));
    }
    if (editing === "rename") {
      const input = h("input.input.hrow__edit", { type: "text", value: renameDraft, maxlength: "120", "aria-label": t("history.renameFor", { title: s.title || t("history.chat") }), oninput: () => { renameDraft = (input as HTMLInputElement).value; } }) as HTMLInputElement;
      input.addEventListener("keydown", (e) => {
        if (e.isComposing || e.keyCode === 229) { e.stopPropagation(); return; } // an IME's Enter or Esc, not ours
        if (e.key === "Enter") { e.preventDefault(); void doRename(s); }
        else if (e.key === "Escape") { e.preventDefault(); action = null; paint(); }
        e.stopPropagation();
      });
      return h(`div.hrow.hrow--editing${isCur ? ".hrow--on" : ""}`, { role: "group", "aria-label": t("history.renameFor", { title: s.title || t("history.chat") }) },
        input,
        h("button.btn.btn--sm.btn--solid", { type: "button", onclick: () => void doRename(s) }, t("common.save")),
        h("button.btn.btn--sm", { type: "button", onclick: () => { action = null; paint(); } }, t("common.cancel")));
    }
    const cmd = !activity && host.resumeCommand(s);
    const done = copied?.id === s.id && copied.section === section;
    return h(`div.hrow${isCur ? ".hrow--on" : ""}`, null,
      section === paperList ? h("button.paper-chat", { type: "button", title, onclick: () => o.resume(s), ...(isCur ? { "aria-current": "true" } : {}) },
        h("span.paper-chat__title", null, title),
        h("span.paper-chat__time", null, status || relTime(s.updatedAt))) :
      h("button.hrow__main", { type: "button", onclick: () => o.resume(s), ...(isCur ? { "aria-current": "true" } : {}) },
        h("span.hrow__t", { title: s.title }, title),
        h("span.hrow__m", null, `${BACKEND_LABEL[s.backend] ?? s.backend} · ${status || relTime(s.updatedAt)}`),
        s.cwd ? h("span.hrow__f", { title: s.cwd }, icon("folder"), h("span", null, shortPath(s.cwd, 30))) : null),
      cmd ? h(`button.${done ? "lnk.hrow__copied" : "iconbtn.iconbtn--sm.hrow__cmd"}`, { type: "button", title: t("history.copyCmd"), "aria-label": done ? t("common.copied") : t("history.copyCmdFor", { title: s.title || t("history.chat") }), onclick: () => void copyCmd(s, section, cmd) }, icon(done ? "check" : "terminal"), done && section === list ? t("common.copied") : null) : null,
      h("button.iconbtn.iconbtn--sm.hrow__ren", { type: "button", "aria-label": t("history.renameFor", { title: s.title || t("history.chat") }), title: t("history.rename"), onclick: () => {
        action = { kind: "rename", section, id: s.id };
        renameDraft = s.title;
        paint();
        env.win.setTimeout(() => section.querySelector<HTMLInputElement>(".hrow__edit")?.select(), 0);
      } }, icon("pencil")),
      h("button.iconbtn.iconbtn--sm.hrow__del", { type: "button", disabled: !!activity, "aria-label": t("history.deleteFor", { title: s.title || t("history.chat") }), title: status || t("common.delete"), onclick: () => { action = { kind: "delete", section, id: s.id }; paint(); } }, icon("trash")));
  };
  const paintPaper = (rows = filtered()) => {
    paper.hidden = !reader.length;
    if (paper.hidden) { setKids(paperList); return; }
    const matches = rows.filter(s => reader.some(key => bySession.get(s.id)?.has(key)));
    setKids(paperList, matches.length ? matches.map(s => sessionRow(s, paperList)) : h("div.hist__empty", null, loading ? t("common.loading") : q.value.trim() ? t("history.noMatch") : t("history.noArticle")));
  };
  const paperChanged = () => {
    const ref = host.currentReader ? host.currentReader() : host.currentContext().find(c => c.kind === "reader")?.ref;
    const next = paperKeys(ref);
    // A note can be created, moved or trashed without switching papers.
    const note = next.length ? host.currentPaperNote?.() : null;
    noteButton.hidden = !note;
    if (reader.join() === next.join()) return note;
    noteError.hidden = true;
    if (action?.section === paperList) action = null;
    reader = next;
    paintPaper();
  };
  noteButton.addEventListener("click", async () => {
    noteError.hidden = true;
    noteButton.disabled = true;
    try {
      await paperChanged()?.open();
    } catch (e) {
      noteError.textContent = t("chat.openFailed", { error: errMessage(e) });
      noteError.hidden = false;
    } finally { noteButton.disabled = false; }
  });
  const paint = () => {
    if (!all) return;
    const needle = q.value.trim().toLowerCase();
    const rows = filtered();
    paintPaper(rows);
    if (!rows.length) {
      setKids(list, h("div.vempty", null, icon("history"),
        h("div.vempty__t", null, needle ? t("history.noMatch") : t("history.none")),
        h("div.vempty__d", null, needle ? t("history.noMatchHint") : t("history.noneHint"))));
      return;
    }
    const out: HTMLElement[] = [];
    if (rows.some((s) => host.resumeCommand(s))) out.push(h("p.hist__note", null, icon("terminal"), t("history.terminalNote")));
    let group = "";
    for (const s of rows) {
      const g = dayGroup(s.updatedAt);
      if (g !== group) { group = g; out.push(h("div.hist__group", null, g)); }
      out.push(sessionRow(s, list));
    }
    setKids(list, out);
  };
  const del = async (s: SavedSession) => {
    if (action?.kind !== "delete" || action.id !== s.id) return;
    action = null;
    if (o.live(s.id)?.busy) { paint(); return; }
    try { await host.deleteSession(s.id); }
    catch (e) { showError(t("history.deleteFailed", { error: errMessage(e) })); return; }
    all = (all ?? []).filter((x) => x.id !== s.id);
    o.deleted(s.id);
    paint();
  };
  // Resolve one transcript at a time, without writing display titles back to storage.
  let generation = 0;
  const previews = async (sessions: SavedSession[], ticket: number) => {
    let changed = 0;
    for (const s of sessions) {
      if (!list.isConnected || ticket !== generation) return;
      const info = await readHistoryInfo(host, s).catch(() => null);
      if (!list.isConnected || ticket !== generation) return;
      if (!info) continue;
      bySession.set(s.id, info.keys);
      if (info.title !== s.title && all?.includes(s)) {
        all = all.map(entry => entry === s ? { ...s, title: info.title } : entry);
      }
      if (++changed % 20 === 0 && !action) paint();
    }
    loading = false;
    if (!action) paint();
  };
  const refresh = () => {
    const ticket = ++generation;
    loading = true;
    paperChanged();
    skeleton();
    host.sessions().then((s) => {
      if (ticket !== generation) return;
      all = s;
      action = null;
      paint();
      void previews(s, ticket);
    }, (e) => {
      if (ticket !== generation) return;
      loading = false;
      paper.hidden = true;
      setKids(list, h("div.vempty", { role: "alert" }, icon("warn"), h("div.vempty__t", null, t("history.loadFailed")), h("div.vempty__d", null, errMessage(e)),
        h("button.btn.btn--sm", { type: "button", onclick: refresh }, t("common.tryAgain"))));
    });
  };
  q.addEventListener("input", () => { action = null; paint(); });
  const el = frame(t("history.title"), o.back, h("div.hist__search", null, q, rowError), paper,
    h("section.hist__all", null, h("h3.hist__heading", null, t("history.all")), list));
  const activityChanged = (s: SavedSession) => {
    if (!all) return;
    all = all.map((entry) => entry.id === s.id ? s : entry);
    if (!action) paint();
    if (!o.live(s.id)?.busy) void previews([s], generation);
  };
  return { el, refresh, activityChanged, paperChanged };
}

// ───────────────────────────── status (the doctor) ─────────────────────────────

export function statusView(host: PanelHost, o: { back(): void; changed(checks: DoctorCheck[]): void; openSettings(): void; initial: DoctorCheck[] | null }): { el: HTMLElement; refresh(): void } {
  const list = h("div.checks");
  const sum = h("div.status__sum", { role: "status" });
  let busy = false;
  const logs = new Map<string, string>();

  const paint = (checks: DoctorCheck[]) => {
    const bad = checks.filter((c) => !c.ok);
    setKids(sum, h("span.status__dot", { "data-ok": String(bad.length === 0) }), bad.length ? t("status.attention", { n: bad.length }) : t("status.allSet"));
    setKids(list, checks.map((c) => {
      const log = h("pre.fixlog", { hidden: !logs.has(c.id), "aria-live": "polite" }, logs.get(c.id) ?? "");
      const p = problem(c.id);
      const fixBtn = c.ok ? null : fixButton(c, ".btn--solid", log, () => { logs.set(c.id, log.textContent ?? ""); refresh(); });
      const settingsBtn = c.id === "backend" && !c.ok ? h("button.btn.btn--sm", { type: "button", onclick: o.openSettings }, t("common.openSettings")) : null;
      return h(`div.check.check--${c.ok ? "ok" : "bad"}`, null,
        h("span.check__i", { "aria-hidden": "true" }, icon(c.ok ? "check" : "warn")),
        h("div.check__tx", null,
          h("div.check__t", null, c.label, h("span.sr", null, c.ok ? t("status.okSr") : t("status.badSr"))),
          c.detail ? h("div.check__d", null, c.detail) : null,
          !c.ok ? h("p.check__help", null, p.help) : null,
          fixBtn || settingsBtn ? h("div.check__acts", null, fixBtn, settingsBtn) : null,
          log));
    }));
  };
  const refresh = () => {
    if (busy) return;
    busy = true;
    sum.textContent = t("common.checking");
    host.doctor().then((checks) => { paint(checks); o.changed(checks); }, (e) => {
      setKids(list, h("div.vempty", { role: "alert" }, icon("warn"), h("div.vempty__t", null, t("status.checkFailed")), h("div.vempty__d", null, errMessage(e))));
      sum.textContent = "";
    }).finally(() => { busy = false; });
  };
  if (o.initial) paint(o.initial);
  const recheck = h("button.btn.btn--sm", { type: "button", onclick: () => refresh() }, icon("retry"), t("common.recheck"));
  const el = frame(t("status.title"), o.back, h("div.status__top", null, sum, recheck), list);
  return { el, refresh };
}

