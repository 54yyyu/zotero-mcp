import type { SavedSession } from "../types.ts";
import { t } from "../i18n.ts";
import type { Chat } from "./chat.ts";
import type { ChipState } from "./context.ts";
import { env, h, icon } from "./dom.ts";
import type { FeedPosition } from "./messages.ts";

// Tab identity survives the first send (when the chat acquires an id). A tab
// holds no transcript or agent process. Conversations still owns both.
export interface ChatTab {
  session?: SavedSession;
  draft?: string;
  chips?: ChipState;
  position?: FeedPosition;
}

interface TabActions {
  activate(tab: ChatTab, keyboard: boolean): void;
  close(tab: ChatTab): void;
  rename(): void;
  activity(id: string): Chat["activity"];
}

/** Keep button nodes stable during streaming updates, including keyboard focus. */
export class ChatTabs {
  readonly el: HTMLElement;
  private list = h("div.tabs__list", { role: "tablist", "aria-label": t("tabs.label") });
  private left: HTMLElement;
  private right: HTMLElement;
  private observer: ResizeObserver;
  private buttons = new Map<ChatTab, { row: HTMLElement; label: HTMLElement; close: HTMLElement }>();
  private current?: ChatTab;
  private actions: TabActions;

  constructor(actions: TabActions) {
    this.actions = actions;
    const arrow = (direction: number, label: string) => h("button.iconbtn.tabs__arrow", {
      type: "button", title: label, "aria-label": label, hidden: true,
      onclick: () => { this.list.scrollLeft += direction * Math.max(92, this.list.clientWidth * .75); },
    }, icon("chev"));
    this.left = arrow(-1, t("tabs.previous"));
    this.right = arrow(1, t("tabs.next"));
    this.el = h("div.tabs", null, this.left, this.list, this.right);
    this.list.addEventListener("wheel", (e) => {
      if (e.ctrlKey || Math.abs(e.deltaX) >= Math.abs(e.deltaY) || this.list.scrollWidth <= this.list.clientWidth) return;
      e.preventDefault();
      this.list.scrollLeft += e.deltaY * (e.deltaMode === 1 ? 28 : 1);
    }, { passive: false });
    this.observer = new env.win.ResizeObserver(() => this.layout());
    this.observer.observe(this.el);
  }

  private layout(): void {
    if (!this.el.clientWidth) return;
    // Compare with the width available without arrows to avoid a resize loop.
    const overflow = this.list.scrollWidth > this.el.clientWidth + 1;
    this.left.hidden = this.right.hidden = !overflow;
    const row = this.current && this.buttons.get(this.current)?.row;
    if (!row) return;
    const rect = row.getBoundingClientRect(), list = this.list.getBoundingClientRect();
    if (rect.left < list.left) this.list.scrollLeft -= list.left - rect.left;
    else if (rect.right > list.right) this.list.scrollLeft += rect.right - list.right;
  }

  private create(tab: ChatTab) {
    const label = h("button.tabs__label", {
      type: "button", role: "tab",
      onclick: () => {
        if (tab === this.current && tab.session) this.actions.rename();
        else this.actions.activate(tab, false);
      },
      onkeydown: (e: KeyboardEvent) => {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        const tabs = [...this.buttons.keys()], i = tabs.indexOf(tab);
        if (e.key === "Delete") { e.preventDefault(); this.actions.close(tab); return; }
        const dest = e.key === "ArrowLeft" ? i - 1 : e.key === "ArrowRight" ? i + 1 :
          e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : null;
        if (dest === null) return;
        e.preventDefault();
        this.actions.activate(tabs[(dest + tabs.length) % tabs.length]!, true);
      },
    });
    const close = h("button.tabs__close", { type: "button", onclick: () => this.actions.close(tab) }, icon("close"));
    const row = h("div.tabs__item", { role: "presentation", onauxclick: (e: MouseEvent) => {
      if (e.button === 1) { e.preventDefault(); this.actions.close(tab); }
    } }, label, close);
    this.list.appendChild(row);
    return { row, label, close };
  }

  update(tabs: ChatTab[], current: ChatTab): void {
    const changed = this.current !== current || tabs.length !== this.buttons.size;
    this.current = current;
    for (const [tab, button] of this.buttons) {
      if (!tabs.includes(tab)) { button.row.remove(); this.buttons.delete(tab); }
    }
    this.el.classList.toggle("tabs--many", tabs.length > 1);
    this.el.hidden = tabs.length === 1 && !current.session;
    for (const tab of tabs) {
      const active = tab === current;
      let button = this.buttons.get(tab);
      if (!button) { button = this.create(tab); this.buttons.set(tab, button); }
      const { row, label, close } = button;
      const name = tab.session?.title || tab.draft?.trim().slice(0, 60) || t("common.newChat");
      const activity = tab.session && this.actions.activity(tab.session.id);
      const status = activity ? t(activity === "waiting" ? "history.waiting" : "history.running") : "";
      const tip = [name, status, active && tab.session && t("header.renameTip")].filter(Boolean).join(" · ");
      if (label.title !== tip || !row.hasAttribute("data-active")) {
        label.textContent = name;
        label.title = tip;
        close.title = t("tabs.close", { title: name });
        close.setAttribute("aria-label", close.title);
        if (status) label.setAttribute("aria-label", tip);
        else label.removeAttribute("aria-label");
        row.dataset.activity = activity || "";
      }
      if (row.dataset.active !== String(active)) {
        row.dataset.active = String(active);
        label.classList.toggle("hd__title", active);
        label.setAttribute("aria-selected", String(active));
        label.tabIndex = active ? 0 : -1;
        close.tabIndex = active ? 0 : -1;
      }
    }
    if (changed) this.layout();
  }

  focusCurrent(): void { if (this.current) this.buttons.get(this.current)?.label.focus({ preventScroll: true }); }
  dispose(): void { this.observer.disconnect(); }
}
