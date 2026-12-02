// What the settings screen changes, as pure functions from the current settings to a patch for
// `host.setSettings`. No DOM, so the save paths are unit-tested against the fake host.
import type { BackendId, BackendStatus, Catalog, ModeOption, PanelSettings, PromptEntry } from "../types.ts";
import { t } from "../i18n.ts";
import type { Key } from "../i18n.ts";

export const BACKENDS: BackendId[] = ["claude-code", "codex", "pi", "opencode", "custom"];

/** Whether `id` appears in the composer's model menu: active always shows, explicit boolean wins, otherwise `available`. */
export function isAgentShown(
  s: PanelSettings,
  statuses: readonly BackendStatus[] | null | undefined,
  id: BackendId,
  active: BackendId = s.backend,
): boolean {
  if (id === active) return true;
  const explicit = s.shownAgents?.[id];
  if (typeof explicit === "boolean") return explicit;
  if (id === "custom" && !s.customAgent?.command) return false;
  const st = statuses?.find((x) => x.id === id);
  return st ? st.available : false;
}

export const visibleBackends = (
  s: PanelSettings,
  statuses: readonly BackendStatus[] | null | undefined,
  active: BackendId = s.backend,
): BackendId[] => BACKENDS.filter((id) => isAgentShown(s, statuses, id, active));

export const setAgentShown = (s: PanelSettings, backend: BackendId, on: boolean): Partial<PanelSettings> =>
  ({ shownAgents: { ...s.shownAgents, [backend]: on } });

/** Friendly one-liners for the permission modes we know; anything else shows the catalog's own words. */
const MODE_HELP: Record<string, Key> = {
  default: "mode.default", acceptEdits: "mode.acceptEdits", plan: "mode.plan", auto: "mode.auto", bypassPermissions: "mode.bypassPermissions",
  "read-only": "mode.readOnly", "workspace-write": "mode.workspaceWrite", agent: "mode.agent", "agent-full-access": "mode.agentFullAccess",
  build: "mode.build",
};
/** Backends with no subscription or API key of ours: they run on the providers set up in the agent itself. */
export const ownProviders = (b: BackendId): boolean => b === "pi" || b === "opencode";

export const modeHelp = (m: ModeOption): string => (MODE_HELP[m.id] ? t(MODE_HELP[m.id]!) : m.description ?? "");

export type PerBackend = "model" | "mode" | "effort";
export type FlagKey = "followFocus" | "attachSelection" | "attachAreas" | "enterToSend" | "showThinking" | "expandTools" | "showUsage" | "openAtStart" | "scrollOnSend" | "translate";

/** Model, mode, effort and the translator's model are saved per backend: ids from one backend mean nothing to another. */
export const setPerBackend = (s: PanelSettings, key: PerBackend | "translateModel", backend: BackendId, id: string): Partial<PanelSettings> =>
  ({ [key]: { ...s[key], [backend]: id } }) as Partial<PanelSettings>;

/** The value in force: the saved choice, else the backend's own default from its catalog ("" when unknown). */
export const effective = (s: PanelSettings, cat: Catalog | undefined, key: PerBackend, backend: BackendId): string => s[key][backend] || cat?.[key] || "";

/** Translate targets: `label` as the language names itself (the settings list), `name` in English (the translator's prompt). */
export const LANGUAGES: { id: string; label: string; name: string }[] = [
  { id: "en", label: "English", name: "English" },
  { id: "zh-Hans", label: "中文 (简体)", name: "Simplified Chinese" },
  { id: "zh-Hant", label: "中文 (繁體)", name: "Traditional Chinese" },
  { id: "ja", label: "日本語", name: "Japanese" },
  { id: "ko", label: "한국어", name: "Korean" },
  { id: "es", label: "Español", name: "Spanish" },
  { id: "fr", label: "Français", name: "French" },
  { id: "de", label: "Deutsch", name: "German" },
  { id: "pt", label: "Português", name: "Portuguese" },
  { id: "it", label: "Italiano", name: "Italian" },
  { id: "ru", label: "Русский", name: "Russian" },
  { id: "ar", label: "العربية", name: "Arabic" },
  { id: "tr", label: "Türkçe", name: "Turkish" },
  { id: "nl", label: "Nederlands", name: "Dutch" },
  { id: "pl", label: "Polski", name: "Polish" },
  { id: "hi", label: "हिन्दी", name: "Hindi" },
  { id: "id", label: "Bahasa Indonesia", name: "Indonesian" },
  { id: "vi", label: "Tiếng Việt", name: "Vietnamese" },
];

export const language = (id: string) => LANGUAGES.find((l) => l.id === id) ?? LANGUAGES[0]!;

/** The language a UI locale ("zh-CN", "pt-BR", "ja-JP") reads; English when it is not in the list. */
export function languageForLocale(locale: string | undefined): string {
  const [lang = "", region = ""] = (locale ?? "").replace("_", "-").split("-");
  if (lang.toLowerCase() === "zh") return /^(tw|hk|mo|hant)$/i.test(region) ? "zh-Hant" : "zh-Hans";
  return LANGUAGES.find((l) => l.id === lang.toLowerCase())?.id ?? "en";
}

export const setFolder = (path: string): Partial<PanelSettings> => ({ chatFolder: path });

/** A long path shortened in the middle ("/Users/me/\u2026/Zotero Chat"), keeping the start and the last folder. */
export function shortPath(p: string, max = 34): string {
  if (p.length <= max) return p;
  const parts = p.split("/");
  const last = parts[parts.length - 1] || parts[parts.length - 2] || p;
  const head = parts.slice(0, 3).join("/");
  const mid = `${head}/\u2026/${last}`;
  if (mid.length <= max) return mid;
  return last.length >= max ? `\u2026${last.slice(-(max - 1))}` : `\u2026/${last}`;
}

export const setAuth = (s: PanelSettings, backend: BackendId, mode: "subscription" | "api-key"): Partial<PanelSettings> => ({ auth: { ...s.auth, [backend]: mode } });
export const setFlag = (key: FlagKey, on: boolean): Partial<PanelSettings> => ({ [key]: on }) as Partial<PanelSettings>;

// prompts: every edit returns a new list (pins and on/off are in skills-model.ts, shared with the skills)
export const editPrompt = (list: PromptEntry[], i: number, patch: Partial<Pick<PromptEntry, "title" | "text">>): PromptEntry[] => list.map((p, k) => (k === i ? { ...p, ...patch } : p));
export const addPrompt = (list: PromptEntry[], id: string): PromptEntry[] => [...list, { id, title: "", text: "" }];
export const removePrompt = (list: PromptEntry[], i: number): PromptEntry[] => list.filter((_, k) => k !== i);

/** The shortcut reference: [what, keys] for this platform. */
export const shortcuts = (mac: boolean, enterToSend: boolean): [string, string][] => [
  [t("keys.toggle"), mac ? "⌘⌥L" : "Ctrl+Alt+L"],
  [t("keys.pinned"), mac ? "⌘⌃ 1–4" : "Ctrl+Alt+1–4"],
  [t("keys.slash"), "/"],
  [t("keys.send"), enterToSend ? "Enter" : mac ? "⌘Enter" : "Ctrl+Enter"],
  [t("keys.newline"), enterToSend ? "Shift+Enter" : "Enter"],
  [t("keys.stop"), "Esc"],
  [t("keys.mention"), "@"],
];
