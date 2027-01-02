// Puts the panel in Zotero's main window. Measured on Zotero 10: #tabs-deck sits in an hbox below the tab bar,
// so a sibling appended to that hbox is right of the library AND of every reader tab, and stays put when tabs switch.
import type { Panel } from "./panel.ts";
import { startupWord } from "../locales/languages.ts";

const XHTML = "http://www.w3.org/1999/xhtml";
const MIN_W = 300;
const MAX_W = 900;

export interface Injected {
  panel: any;
  toggleButton: any;
  /** Loads and mounts the panel on first use. */
  ensure(): Panel;
  /** The panel if it has been loaded; null before. */
  loaded(): Panel | null;
  show(): void;
  hide(): void;
  toggle(): void;
  isOpen(): boolean;
  remove(): void;
}

// Cropped tight to the box so it fills the button like Zotero's own 16px icons; the viewBox sits a little low so the box (not its tail)
// is what is centred.
const ICON = "data:image/svg+xml;utf8," + encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="9 -1 110 125" fill="none" stroke="context-stroke" stroke-linecap="round" stroke-linejoin="round"><path stroke-width="11" d="M40 12H88a26 26 0 0 1 26 26V78a26 26 0 0 1-26 26H62L38 118V104H40a26 26 0 0 1-26-26V38a26 26 0 0 1 26-26Z"/><path stroke-width="13" d="M47 39H81L47 77H81"/></svg>');

/** A PDF reader zoomed to a fixed percentage keeps its page width when the panel narrows it, so the page spills out of the
 *  view. Fit-modes (page-width, auto, page-fit) refit on their own; a fixed zoom that now overflows becomes page-width. */
function refitReaders(): void {
  for (const reader of Zotero.Reader._readers) {
    const viewer = reader._internalReader?._primaryView?._iframeWindow?.PDFViewerApplication?.pdfViewer;
    const box = viewer?.container;
    if (box && box.clientWidth > 0 && box.scrollWidth > box.clientWidth + 1 && !isNaN(Number(viewer.currentScaleValue))) viewer.currentScaleValue = "page-width";
  }
}

export function injectPanel(win: any, load: (shadow: ShadowRoot) => Panel, prefs: { get(k: string): any; set(k: string, v: any): void; json<T>(k: string, fallback: T): T }): Injected | null {
  const doc = win.document;
  const deck = doc.getElementById("tabs-deck");
  const row = deck?.parentElement;
  if (!deck || !row) return null;

  const width = Math.min(MAX_W, Math.max(MIN_W, Number(prefs.get("width")) || 400));

  // The panel: a vbox sibling of the deck, with a drag handle on its left edge.
  const panel = doc.createXULElement("vbox");
  panel.id = "zmc-panel";
  // The reader and the notes pane have their own minimum widths. Let flexbox borrow space from
  // our preferred width and give it back when notes close. Below all three minima, keep the
  // composer reachable at the window edge without changing Zotero's own splitters or preferences.
  panel.style.cssText = `box-sizing: border-box; flex: 0 1 auto; width: ${width}px; min-width: min(${MIN_W}px, 100%); max-width: min(${MAX_W}px, 100%); position: relative; overflow: hidden; border-inline-start: 1px solid var(--fill-quinary, rgba(128,128,128,.25));`;
  const surface = doc.createElementNS(XHTML, "div");
  surface.id = "zmc-root";
  surface.style.cssText = "flex: 1 1 auto; min-height: 0; width: 100%; display: flex; flex-direction: column;";
  const shadow = surface.attachShadow({ mode: "open" });
  const handle = doc.createElementNS(XHTML, "div");
  handle.id = "zmc-resize";
  handle.style.cssText = "position: absolute; inset-block: 0; inset-inline-start: -3px; width: 7px; cursor: col-resize; touch-action: none; z-index: 10;";
  panel.append(surface, handle);
  row.appendChild(panel);

  handle.addEventListener("pointerdown", (e: PointerEvent) => {
    if (e.button !== 0 || !e.isPrimary) return;
    handle.setPointerCapture(e.pointerId);
    const startX = e.screenX, startW = panel.getBoundingClientRect().width;
    const before = panel.style.width;
    const dir = win.getComputedStyle(panel).direction === "rtl" ? -1 : 1;
    const move = (m: PointerEvent) => {
      if (m.pointerId !== e.pointerId) return;
      const dx = (startX - m.screenX) * dir;
      const w = Math.min(MAX_W, Math.max(MIN_W, Math.round(startW + dx)));
      panel.style.width = dx ? `${w}px` : before;
    };
    const up = (end: PointerEvent) => {
      if (end.pointerId !== e.pointerId) return;
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("lostpointercapture", up);
      if (end.type !== "pointerup") panel.style.width = before;
      else if (panel.style.width !== before) prefs.set("width", parseInt(panel.style.width, 10));
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("lostpointercapture", up);
  });

  // Whenever the panel's width changes (opening, dragging), once pdf.js has laid out at the new size, refit a fixed zoom;
  // and when a tab is shown, since a reader in the background was not laid out while the panel moved.
  let refit = 0;
  const later = () => { win.clearTimeout(refit); refit = win.setTimeout(refitReaders, 150); };
  // A XUL row can overflow its viewport even with sticky positioning. At the
  // minimum width align the visible edge explicitly without resizing the reader.
  let inset = 0;
  const align = () => {
    if (panel.hidden) return;
    const bounds = row.getBoundingClientRect(), rect = panel.getBoundingClientRect();
    const rtl = win.getComputedStyle(panel).direction === "rtl";
    const excess = rtl ? Math.max(0, bounds.left) - rect.left : rect.right - Math.min(win.innerWidth, bounds.right);
    const next = Math.max(0, Math.round(inset + excess));
    if (next === inset) return;
    inset = next;
    panel.style.insetInlineEnd = inset ? `${inset}px` : "";
    panel.style.zIndex = inset ? "2" : "";
  };
  const resizes = new win.ResizeObserver(() => { align(); later(); });
  resizes.observe(panel);
  resizes.observe(row);
  for (const sibling of row.children) if (sibling !== panel) resizes.observe(sibling);
  win.addEventListener("resize", align);
  const tabs = Zotero.Notifier.registerObserver({ notify: (event: string) => { if (event === "select" && open) later(); } }, ["tab"], "zmc-refit");

  // The close button inside the panel (ui/ has no other way to reach us).
  surface.addEventListener("zmc-close", () => set(false));

  // The UI, agent and host load the first time the panel is shown; with the panel closed they cost nothing.
  let panelApi: Panel | null = null;
  const ensure = () => {
    if (!panelApi) { panelApi = load(shadow); panelApi.setVisible(open); }
    return panelApi;
  };

  // Toolbar toggle, in the tab bar's own toolbar (right of the tabs menu).
  const toolbar = doc.getElementById("zotero-tabs-toolbar");
  const button = doc.createXULElement("toolbarbutton");
  button.id = "zmc-toggle";
  button.className = "zotero-tb-button";
  const chat = startupWord("chat", prefs.json<{ uiLanguage?: string }>("settings", {}).uiLanguage, Zotero.locale);
  button.setAttribute("tooltiptext", chat);
  button.setAttribute("aria-label", chat);
  button.style.cssText = `-moz-context-properties: stroke; stroke: currentColor; list-style-image: url("${ICON}");`;
  toolbar?.insertBefore(button, doc.getElementById("zotero-tb-tabs-menu")?.nextSibling ?? null);

  let open = prefs.json<{ openAtStart?: boolean }>("settings", {}).openAtStart === true;
  const apply = () => {
    panel.hidden = !open;
    if (open) button.setAttribute("open", "true"); else button.removeAttribute("open");
    button.setAttribute("aria-pressed", String(open));
  };
  const set = (v: boolean) => {
    open = v;
    apply();
    panelApi?.setVisible(v); // closed, the panel watches nothing (context.ts); it catches up when shown
    if (v) ensure().api.focusComposer();
  };
  button.addEventListener("command", () => set(!open));
  apply();
  // Set to open at start: load once Zotero is idle, so its own startup is not delayed.
  if (open) win.requestIdleCallback(() => { if (open) ensure(); }, { timeout: 5000 });

  // Keyboard: toggle, and the prompt slots.
  const mac = Zotero.isMac;
  const onKey = (e: KeyboardEvent) => {
    const mod = mac ? e.metaKey : e.ctrlKey;
    if (mod && e.altKey && !e.shiftKey && e.code === "KeyL") { e.preventDefault(); set(!open); return; }
    const slotMod = mac ? e.metaKey && e.ctrlKey : e.ctrlKey && e.altKey;
    const m = /^Digit([1-4])$/.exec(e.code);
    if (slotMod && m) { e.preventDefault(); if (!open) set(true); ensure().api.runPrompt(Number(m[1])); }
  };
  win.addEventListener("keydown", onKey, true);

  return {
    panel, toggleButton: button, ensure, loaded: () => panelApi,
    show: () => set(true), hide: () => set(false), toggle: () => set(!open), isOpen: () => open,
    remove() {
      win.removeEventListener("keydown", onKey, true);
      win.clearTimeout(refit);
      resizes.disconnect();
      win.removeEventListener("resize", align);
      Zotero.Notifier.unregisterObserver(tabs);
      panelApi?.dispose();
      button.remove();
      panel.remove();
    },
  };
}
