// The heavy half, loaded the first time the panel opens (panel.js): host, agent runtime and UI.
// plugin.js, which Zotero loads at startup, only owns the container, the button and the shortcuts.
import type { BackendId, Catalog, PanelHost } from "../types.ts";
import { createRuntime } from "../agent/index.ts";
import { readClaudeProfile, usesClaudeProfile } from "./claude-profile.ts";
import { withDefaults } from "./defaults.ts";
import { createHost, type HostBundle } from "./host.ts";
import * as keychain from "./keychain.ts";
import { PREFIX, prefs } from "./settings.ts";
import { createTranslator, type Translator } from "./translate.ts";
import { agyText } from "../agent/agy-text.ts";
import { prepareAgyText } from "./agy-text.ts";
import { createPopupTranslate } from "./translate-view.ts";
import { createSettingsHost, type SettingsHostOptions } from "./settings-host.ts";
import { createGeckoSpawner } from "./spawn-gecko.ts";
import { mountPanel } from "../ui/index.ts";
import { mountSettings } from "../ui/pane.ts";

export interface Panel {
  bundle: HostBundle;
  host: PanelHost;
  api: ReturnType<typeof mountPanel>;
  /** The panel was shown or hidden: hidden, it follows nothing in Zotero (no timer, no reaction to item or tab events). */
  setVisible(on: boolean): void;
  dispose(): void;
}

export function createPanel(opts: SettingsHostOptions & { id: string; shadow: ShadowRoot }): Panel {
  const bundle = createHost(opts);
  const api = mountPanel(opts.shadow, bundle.host);
  // Focus in the composer: a message is coming, so the open paper's text is prepared now, not when it is sent.
  let visible = false;
  const focus = (e: Event) => {
    if ((e.target as Element | null)?.matches?.("textarea.cin")) {
      if (visible) bundle.dictation?.warm();
      bundle.prefetchPaper();
    }
  };
  const hover = (e: Event) => {
    if (visible && (e.target as Element | null)?.closest?.("button.mic")) bundle.dictation?.warm();
  };
  opts.shadow.addEventListener("focusin", focus);
  opts.shadow.addEventListener("pointerover", hover);
  return {
    bundle, host: bundle.host, api,
    setVisible(on) {
      visible = on;
      if (on) bundle.dictation?.warm();
      else { api.stopDictation(); bundle.dictation?.close(); }
      bundle.context.setActive(on);
    },
    dispose() {
      opts.shadow.removeEventListener("focusin", focus);
      opts.shadow.removeEventListener("pointerover", hover);
      api.dispose();
      bundle.dispose();
    },
  };
}

/**
 * Zotero's Settings pane: the settings screen in `root` (an element of the Settings window), on its own settings host.
 * Nothing is started by opening it: detect() only looks for the CLIs, and a catalog is shown at once only when an open
 * panel has already read it (`known`); otherwise the Agent card offers a button.
 */
export function createSettingsPane(opts: SettingsHostOptions & { root: HTMLElement; known(b: BackendId): Catalog | undefined }): { dispose(): void } {
  const sh = createSettingsHost(opts);
  const own = createRuntime({ spawner: createGeckoSpawner(), bridgeDir: PathUtils.join(opts.dataDir, "bridges"), customAgent: () => sh.host.getSettings().customAgent,
    claudeProfile: () => readClaudeProfile(sh.host.getSettings()) });
  const runtime = { detect: () => own.detect(), catalog: (b: BackendId) => { const k = opts.known(b); return k ? Promise.resolve(k) : own.catalog(b); } };
  const ui = mountSettings(opts.root.shadowRoot ?? opts.root.attachShadow({ mode: "open" }), { ...sh.host, runtime }, (b) => !!opts.known(b));
  return { dispose() { ui.dispose(); sh.dispose(); } };
}

/**
 * The reader's Translate, made on the first press: a translator with its own runtime and folder (`<dataDir>/translate`,
 * never the chat folder), and the result in the selection popup. The settings are read from the pref on each press; a
 * change there closes a session started for other ones.
 */
export function createTranslate(opts: { dataDir: string; known(b: BackendId): Catalog | undefined }): { toggle(event: any, box: Element, button: HTMLElement): void; revive(event: any, box: Element, button: HTMLElement): void; translator: Translator; dispose(): void } {
  const settings = () => {
    const s = withDefaults(prefs.json("settings", {}), Zotero.locale);
    return s.backend === "custom" ? { ...s, translate: false } : s;
  };
  const dir = PathUtils.join(opts.dataDir, "translate");
  const translator = createTranslator({
    known: opts.known,
    antigravity(prompt, model) {
      const win = Zotero.getMainWindow();
      const controller = new win.AbortController();
      const cwd = PathUtils.join(dir, "antigravity");
      const answer = prepareAgyText(cwd).then(() => agyText(createGeckoSpawner(), {
        cwd, prompt, model, env: {}, timeoutMs: 60_000, signal: controller.signal,
      }));
      return { answer, cancel: () => controller.abort() };
    },
    runtime: createRuntime({ spawner: createGeckoSpawner(), bridgeDir: PathUtils.join(opts.dataDir, "bridges"),
      claudeProfile: () => readClaudeProfile(settings()) }),
    settings,
    async cwd() { await IOUtils.makeDirectory(dir, { createAncestors: true, ignoreExisting: true }); return dir; },
    async env(s) {
      const name = keychain.API_KEY_ENV[s.backend];
      const key = s.auth[s.backend] === "api-key" && name && !(s.backend === "claude-code" && usesClaudeProfile(s)) ? await keychain.getApiKey(s.backend) : null;
      return key ? { [name!]: key } : {};
    },
  });
  const observer = Zotero.Prefs.registerObserver(`${PREFIX}settings`, () => translator.settingsChanged(), true);
  const view = createPopupTranslate(translator, { settings, copy: (text) => Zotero.Utilities.Internal.copyTextToClipboard(text) });
  return { toggle: view.toggle, revive: view.revive, translator, dispose() { Zotero.Prefs.unregisterObserver(observer); void translator.dispose(); } };
}
