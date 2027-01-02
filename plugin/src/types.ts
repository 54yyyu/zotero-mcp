// The contract between the three layers of the chat plugin. Read plugin/DESIGN.md first.
//
//   agent/  speaks ACP to a bridge process and emits ChatEvents      (no DOM, no Zotero)
//   ui/     renders ChatEvents and collects input                     (DOM only, no Zotero, no Subprocess)
//   zotero/ glues the two to Zotero: context, reader, storage, spawn  (the only layer that touches Zotero APIs)
//
// Only erasable TypeScript (no enum, no parameter properties, no namespaces): node runs these files
// directly in tests and esbuild bundles them for Gecko. Relative imports carry the `.ts` extension.

// ───────────────────────────── Zotero references ─────────────────────────────

/** Enough to find a thing in Zotero again. Page numbers are 0-based `pageIndex` plus the printed `pageLabel`. */
export interface ZoteroRef {
  /** 1 = My Library; a group library's id otherwise. */
  libraryID: number;
  itemKey?: string;
  /** The PDF/EPUB/snapshot attachment, when the thing lives in one. */
  attachmentKey?: string;
  pageIndex?: number;
  pageLabel?: string;
  annotationKey?: string;
  collectionKey?: string;
}

/** A small card of context attached to the next message. */
export interface ContextChip {
  id: string;
  /** `paper`: for the agent only, never shown (zotero/paper.ts): a paper's metadata, or where its full text's file is. */
  /** `image`: a picture the user pasted or dropped (ui/images.ts), not from Zotero. */
  /** `file`: the contents of an explicitly chosen document. Its name, never its path, is the label. */
  kind: "item" | "reader" | "selection" | "area" | "annotation" | "collection" | "note" | "paper" | "image" | "file";
  /** What the chip says: "Bell 2017", "Text Selection", "Selected Area · p.19". */
  label: string;
  /** Added by the panel because the user's focus moved there; false = the user added it. */
  auto: boolean;
  /** Survives focus changes (the bookmark toggle on the chip). Auto chips that are not pinned are replaced. */
  pinned: boolean;
  ref: ZoteroRef;
  /** Selection / annotation text, or the passage the chip stands for. */
  text?: string;
  /** A selected area or a pasted picture as a PNG (base64, no data: prefix). */
  image?: { mime: "image/png"; data: string };
  /** Sent unchanged earlier in this chat (ui/economy.ts): the agent gets one short reminder, never the text or image again. */
  repeat?: boolean;
}

/** What a transcript keeps of a chip (no image bytes). */
export type ChipSummary = Pick<ContextChip, "id" | "kind" | "label" | "ref"> & { text?: string };

// ───────────────────────────── Transcript events ─────────────────────────────

export type ToolKind = "read" | "edit" | "delete" | "move" | "search" | "execute" | "think" | "fetch" | "switch_mode" | "other";
export type ToolStatus = "pending" | "running" | "done" | "failed";

export interface PermissionOption {
  id: string;
  name: string;
  /** allow_once | allow_always | reject_once | reject_always (ACP's own kinds). */
  kind: string;
}

export interface Usage {
  inputTokens?: number;
  outputTokens?: number;
  /** USD, when the backend can price it. */
  costUsd?: number;
  /** How full the agent's context window is (ACP `usage_update` used / size), when the backend says. */
  contextUsed?: number;
  contextSize?: number;
}

/**
 * Everything a conversation is made of. `agent/` emits these while a turn runs, `ui/` folds them into
 * a transcript (ui/transcript.ts `applyEvent`, a pure function), and a session's saved history is the
 * list of them, replayed through the same function. Events that carry an `id` are upserts.
 */
export type ChatEvent =
  | { t: "user"; id: string; text: string; chips: ChipSummary[] }
  | { t: "turn_start"; turn: string }
  | { t: "steer"; turn: string; text: string }
  | { t: "thought"; turn: string; delta: string }
  | { t: "text"; turn: string; delta: string }
  | { t: "tool"; turn: string; id: string; title: string; kind: ToolKind; status: ToolStatus; input?: unknown; output?: string; /** The tool's own name when the bridge reports one (Claude: "Bash", "Read"); fall back to title/kind. */ name?: string }
  | { t: "plan"; turn: string; entries: { content: string; status: "pending" | "in_progress" | "completed" }[] }
  | { t: "permission"; turn: string; id: string; title: string; kind: ToolKind; input?: unknown; options: PermissionOption[]; resolved?: string; name?: string }
  | { t: "turn_end"; turn: string; stop: "end_turn" | "cancelled" | "max_tokens" | "refusal" | "error"; usage?: Usage }
  | { t: "session_title"; /** The agent's own name for this conversation (ACP `session_info_update`), whenever it arrives. */ title: string }
  | { t: "notice"; level: "info" | "warn" | "error"; message: string; hint?: string; /** The agent summarised older turns: what was sent before may be gone. */ compacted?: boolean;
      /** The context window's fill right after a compaction the user asked for (no turn_end carries it). */ context?: { used: number; size: number } };

// ───────────────────────────── agent/ ─────────────────────────────

export type BuiltinBackendId = "claude-code" | "codex" | "pi" | "opencode" | "antigravity";
export type BackendId = BuiltinBackendId | "custom";
export type BackendValues<T> = Record<BuiltinBackendId, T> & Partial<Record<"custom", T>>;

/** A user-installed stdio ACP agent. Arguments are literal argv entries, never a shell command. */
export interface CustomAgentConfig {
  label: string;
  command: string;
  args: string[];
  env: Record<string, string>;
}

export interface ModelOption { id: string; name: string; description?: string }
export interface ModeOption { id: string; name: string; description?: string }

/** Whether a backend can run here, as `detect()` measured it. `reason` is shown to the user when it cannot. */
export interface BackendStatus {
  id: BackendId;
  label: string;
  available: boolean;
  /** "node not found", "claude is not logged in", ... */
  reason?: string;
  /** How the user is signed in, when the bridge says ("Claude Max"); empty for API-key mode. */
  account?: string;
  /** The model pinned by the locally selected Claude Code API profile. */
  profileModel?: string;
}

export interface StartOpts {
  backend: BackendId;
  /** The agent's working directory (the chat workspace). */
  cwd: string;
  /** Append to the agent's system prompt (the brief: where it is, how to cite). */
  brief: string;
  /** Continue a saved conversation (ACP session/load). */
  resumeSessionId?: string;
  model?: string;
  /** A permission mode id from the backend's own list (Claude: default | acceptEdits | plan | auto | bypassPermissions; Codex: read-only | workspace-write | agent | agent-full-access). */
  mode?: string;
  /** Reasoning effort / thinking level, from the backend's own list (`Catalog.efforts`). */
  effort?: string;
  /**
   * How the user pays. "subscription" strips the backend's API-key variables from the login-shell env, so a key the user
   * exported for other tools cannot silently turn a subscription chat into API billing. "api-key" leaves env alone.
   */
  auth?: "subscription" | "api-key";
  /** Codex subscription speed, independent of reasoning effort. Omitted follows the bridge. */
  fast?: boolean;
  /** Folders put first on the agent's PATH: where zotero-cli lives when the login PATH lacks it (`~/.local/bin` right after the plugin installed it). */
  path?: string[];
  /** A throwaway session (reading a catalog): the backend is asked not to keep it. Claude honours that; Codex and pi cannot, so their probe leaves one small session file. */
  ephemeral?: boolean;
  /** Extra environment for the bridge, e.g. ANTHROPIC_API_KEY for API mode. */
  env?: Record<string, string>;
  /**
   * A session that can only answer (the translator): `brief` is its whole system prompt, and nothing of the user's setup
   * loads. Claude: the brief replaces Claude Code's prompt, no tools, no settings, skills or MCP servers, not kept. Codex:
   * read-only sandbox, no network or web search, never asks. pi: started with --no-tools, no extensions, skills or context
   * files, no session kept. Every permission request is still the caller's to refuse.
   */
  locked?: boolean;
  /** A Claude API profile pins its model as well as its credentials. */
  claudeProfile?: boolean;
}

export interface PromptInput {
  text: string;
  images?: { mime: string; data: string }[];
}

/** One running conversation with an agent. */
export interface AgentSession {
  readonly sessionId: string;
  readonly backend: BackendId;
  readonly account?: string;
  readonly supportsImages: boolean;
  models(): ModelOption[];
  currentModel(): string | undefined;
  /** The model the agent started this session on by itself, before any explicit choice (unknown after a resume). */
  defaultModel(): string | undefined;
  modes(): ModeOption[];
  currentMode(): string | undefined;
  /** Reasoning effort levels the backend offers (Claude's effort, pi's thinking level, Codex's low..max); empty when it has none. */
  efforts(): ModeOption[];
  currentEffort(): string | undefined;
  currentFast?(): boolean | undefined;
  setFast?(on: boolean): Promise<void>;
  setModel(id: string): Promise<void>;
  setMode(id: string): Promise<void>;
  setEffort(id: string): Promise<void>;
  /** Events for this session; returns the unsubscribe. Replayed history from session/load is NOT emitted here. */
  on(listener: (ev: ChatEvent) => void): () => void;
  /** Runs one turn; resolves when it ends (its `turn_end` has been emitted). Rejects only if the bridge died. */
  prompt(input: PromptInput): Promise<void>;
  /** Append a user instruction to the live prompt. Never retry an unconfirmed delivery. */
  readonly canSteer?: boolean;
  steer?(text: string): Promise<boolean>;
  cancel(): Promise<void>;
  /** The bridge offers `/compact` (claude-agent-acp does) and the conversation has begun: `compact()` can run. */
  readonly canCompact: boolean;
  /** Summarise the conversation now. Emits one notice (compacted, with the new fill, or why not); no turn. Rejects only if the bridge died. */
  compact(): Promise<void>;
  /** Answer a `permission` event. */
  respondPermission(id: string, optionId: string | null): void;
  close(): Promise<void>;
}

/** What a backend offers, readable before any chat exists (the settings page lists these). */
export interface Catalog {
  models: ModelOption[];
  modes: ModeOption[];
  efforts: ModeOption[];
  /** The agent's own defaults: what a session with no explicit choice starts on. */
  model?: string;
  mode?: string;
  effort?: string;
}

export interface AgentRuntime {
  detect(): Promise<BackendStatus[]>;
  start(opts: StartOpts): Promise<AgentSession>;
  /** The backend's models, modes and efforts. Cached after the first call (which starts a short-lived bridge). */
  catalog(backend: BackendId): Promise<Catalog>;
  /** The catalog if it is known without starting anything (a session said it, this run or an earlier one); undefined otherwise. */
  cached?(backend: BackendId): Promise<Catalog | undefined>;
}

// ─────────────────── process spawning (injected into agent/) ───────────────────

export interface Proc {
  readonly drained?: Promise<unknown>;
  readonly pid: number;
  write(data: string): void;
  /** Signal EOF after all queued writes, for a single request passed on stdin. */
  endInput?(): void;
  /** Called with each complete stdout line (no newline). */
  onStdoutLine(cb: (line: string) => void): void;
  onStderr(cb: (chunk: string) => void): void;
  /** Resolves with the exit code (null when killed by a signal). */
  readonly exited: Promise<number | null>;
  /** SIGTERM, then SIGKILL after a grace period; resolves when gone. */
  kill(): Promise<void>;
}

/** agent/ never imports node:child_process or Gecko's Subprocess; it is handed one of these. */
export interface Spawner {
  /** Windows: no /bin/sh, `;`-separated PATH, executables found through PATHEXT (findBinary), npm's `.cmd` shims. */
  readonly windows?: boolean;
  spawn(command: string, args: string[], opts: { cwd?: string; env: Record<string, string> }): Promise<Proc>;
  /** Run to completion; stdout and stderr captured. */
  run(command: string, args: string[], opts: { cwd?: string; env: Record<string, string>; timeoutMs?: number }): Promise<{ code: number | null; stdout: string; stderr: string }>;
  /** The environment a Dock-launched app lacks: the user's login-shell PATH and friends, merged over the process env. */
  baseEnv(): Promise<Record<string, string>>;
  /** Optional native PATH search (Gecko's Subprocess.pathSearch on Windows avoids OEM-codepage corruption in where.exe stdout). */
  pathSearch?(name: string, env: Record<string, string>): Promise<string | null>;
}

// ───────────────────────────── ui/ ─────────────────────────────

/** `page`: the open reader's current page, which chipFor() turns into an image chip. */
export interface ItemHit { ref: ZoteroRef; title: string; subtitle: string; kind: "item" | "collection" | "annotation" | "page" }

/** What "Save as note" hands the host. The i-th closed ```svg block of `markdown` becomes `images[i]` (a PNG); without one it stays code. */
export interface NoteRequest {
  title?: string;
  markdown: string;
  /** Capture the destination before PNG rendering or editing the text takes time. */
  images?: (NoteImage | null)[] | (() => Promise<(NoteImage | null)[]>);
  /** Only chats append. An individual diagram joins the same notebook without a model call. */
  chat?: Pick<SavedSession, "id" | "title">;
  polish?: { question: string; backend: BackendId; model?: string; keyLogin?: boolean };
}
/** A PNG and the size to show it at in the note (CSS px). */
export interface NoteImage { data: Uint8Array; width: number; height: number }
/** `uri` selects the note in Zotero (`zotero://select/...`); `itemKey` is the parent item, absent for a standalone note. */
export interface SavedNote { noteKey: string; itemKey?: string; uri: string; polished?: boolean }

export interface PromptEntry {
  id: string;
  title: string;
  text: string;
  /** 1–4: pinned (a button on a new chat) and bound to Cmd+Ctrl+N (mac) / Ctrl+Alt+N. One slot per prompt or skill. */
  slot?: number;
  /** Hidden from the `/` menu and the pins. */
  off?: boolean;
}

/** A skill: plain Markdown instructions in `<skills dir>/<name>/SKILL.md` (frontmatter name + description, then the body). */
export interface SkillEntry { name: string; description: string; /** create-skill, shipped with the plugin: not edited or deleted. */ builtin?: boolean }

/** What "Add skill…" found in a SKILL.md (with its folder) or a loose .md file, shown in full before anything is copied. */
export interface SkillImport {
  /** The SKILL.md or .md file picked. */
  source: string;
  /** A loose .md file: it becomes the SKILL.md of a new folder. */
  loose: boolean;
  text: string;
  /** Proposed from the frontmatter, else from the text or the file name. */
  name: string;
  description: string;
  /** Files beside SKILL.md that are copied (relative paths). */
  copy: string[];
  /** Files left out and why; `keepable` ones are copied only if the user keeps them after a warning. */
  skip: { path: string; reason: string; keepable: boolean }[];
}

/** The user's skills folder (`<profile>/zotero-chat/skills`). Nothing here runs until the panel or the settings ask. */
export interface SkillHost {
  /** The folder, shown in the settings. */
  readonly dir: string;
  /** The skills in it (cached; a changed SKILL.md is read again), then the built-in ones. */
  list(): Promise<SkillEntry[]>;
  read(name: string): Promise<string>;
  write(name: string, text: string): Promise<void>;
  remove(name: string): Promise<void>;
  reveal(): Promise<void>;
  /** A file picker (a skill's SKILL.md, or any .md file), then `inspect`; null when cancelled. */
  pick(): Promise<SkillImport | null>;
  inspect(path: string): Promise<SkillImport>;
  /** Copies SKILL.md (with this name and description) and the plain files; the skipped keepable ones only with `keepSkipped`. */
  add(plan: SkillImport, o: { name: string; description: string; keepSkipped: boolean }): Promise<void>;
  /** Puts the skill into the agent's folder (`.agents/skills` and `.claude/skills`); returns its SKILL.md path relative to `cwd`. */
  use(name: string, cwd: string): Promise<string>;
}

export interface PanelSettings {
  backend: BackendId;
  customAgent?: CustomAgentConfig;
  /** Per backend; "" means the backend's own default. Ids are the backend's, so they are never shared between backends. */
  model: BackendValues<string>;
  mode: BackendValues<string>;
  effort: BackendValues<string>;
  codexFast?: boolean;
  /** Per backend: run on the user's subscription (bridge login) or on an API key kept in the OS keychain. */
  auth: BackendValues<"subscription" | "api-key">;
  /** Use endpoint, credential and model together from the user's Claude Code settings. */
  claudeProfile?: boolean;
  prompts: PromptEntry[];
  /** Per skill name: its pin slot (shared with the prompts' slots) and whether it is turned off. */
  skills?: Record<string, { slot?: number; off?: boolean }>;

  // What the agent is told about the user's focus.
  /** The panel follows the reader / library selection and attaches it. Off: only what the user adds with + or @. */
  followFocus: boolean;
  /** The text selected in the reader is attached automatically. */
  attachSelection: boolean;
  /** A selected area is attached as an image (costs tokens, and sends the picture to the agent's provider). */
  attachAreas: boolean;

  // How the chat behaves.
  /** true: Enter sends, Shift+Enter is a newline. false: Cmd/Ctrl+Enter sends. */
  enterToSend: boolean;
  showThinking: boolean;
  /** Tool steps start expanded. */
  expandTools: boolean;
  /** Tokens and cost under each answer. */
  showUsage: boolean;
  /** The panel is open when Zotero starts. */
  openAtStart: boolean;
  /** The first-run welcome (agent choice and setup check) has been finished or skipped. */
  welcomed: boolean;
  /** true: sending scrolls the feed to the newest message. false: the feed holds the reader's position (a reader at the bottom still follows the stream). */
  scrollOnSend: boolean;
  /** How a new chat is first named: the agent's own summary (falling back to the focused paper, then the question), the paper focused at the first question, or the question text. Snapshotted onto each chat when it is named. */
  titleSource: "agent" | "paper" | "question";
  /** Where new chats run: the agent's working directory, and where the zotero-cli skill is installed. "" = the default folder. */
  chatFolder: string;

  // Translate, in the reader's text selection popup.
  /** The popup shows a Translate button. */
  translate: boolean;
  /** The target language's id (ui/settings-model.ts LANGUAGES); the default follows Zotero's own language. */
  translateTo: string;
  /** Per backend: the translator's model; "" = the fastest one the backend offers. */
  translateModel: BackendValues<string>;
  /** The panel's own language (src/locales/languages.ts UI_LANGUAGES); "" follows Zotero's. */
  uiLanguage: string;
  appearance: Appearance;
}

/** How the panel looks (ui/appearance.ts validates it and applies it). */
export interface Appearance {
  /** Translucent surfaces over a soft backdrop; off is the flat look. */
  glass: boolean;
  /** "" = our red; otherwise "#rrggbb". */
  accent: string;
  /** "none", a preset gradient's id (ui/appearance.ts BACKGROUNDS), or "image" (the picture saved by chooseImage). */
  background: string;
  /** The saved picture's original file name, "" when there is none (the picture itself is a file in the data dir, not a pref). */
  image: string;
  /** 0-100: how much of the picture shows through the veil. */
  imageVisibility: number;
  /** 0-20 px. */
  imageBlur: number;
  textSize: "small" | "default" | "large";
  /** Percent of the chosen text size for chat messages and formulas only. */
  chatZoom: number;
  density: "compact" | "comfortable";
}

export interface SavedSession {
  id: string;
  title: string;
  /** The naming scheme this chat started under (the setting, snapshotted at its first message). Absent on chats saved before it existed: those behave as "agent". */
  titleSource?: "agent" | "paper" | "question";
  /** Set by a user rename: no automatic source ever changes the title again. */
  titleLocked?: boolean;
  backend: BackendId;
  /** The folder the chat ran in. Agents find a session by its folder, so resuming (here or in a terminal) needs this one, not the current setting. */
  cwd: string;
  /** The bridge's session id, for session/load. */
  agentSessionId: string;
  /** Incremented on rewind. Older windows must not append to the rewritten conversation. */
  revision?: number;
  /** A new agent needs the history preceding this user message. Empty until the next send. */
  historyBefore?: string;
  updatedAt: number;
}

export interface DoctorCheck {
  id: "zotero-api" | "write-access" | "cli" | "node" | "backend";
  ok: boolean;
  label: string;
  detail?: string;
  /** A fix the panel can run itself, named for its button ("Install zotero-cli"). */
  fix?: { label: string; run: () => AsyncIterable<string> };
}

/** What `ui/` needs from the outside world. Implemented by zotero/host.ts; ui/ ships a fake for preview and tests. */
export interface Dictation {
  stop(): void;
  readonly done: Promise<void>;
}

export interface SideQuestion {
  backend: BackendId;
  model?: string;
  keyLogin?: boolean;
  context: string;
  attachments?: ContextChip[];
  history: { question: string; answer: string }[];
  question: string;
}

export interface PanelHost {
  /** Temporary follow-ups do not use the main thread or its history store. */
  askSide?(request: SideQuestion, signal: AbortSignal): Promise<string>;
  openSideWindow?(): Window;
  /** User-chosen files only. The picker belongs to the window that opened it. */
  pickFiles?(doc: Document): Promise<File[]>;
  extractPDF?(file: File): Promise<string>;
  /** Resolve explicitly dropped library sources for a tool-free follow-up. */
  sideSources?(chips: ContextChip[]): Promise<ContextChip[]>;
  dictate?(ready: () => void, text: (phrase: string) => void): Dictation;
  runtime: AgentRuntime;
  skills: SkillHost;

  /** The chips for wherever the user's focus is now (open reader, library selection, text selection). */
  currentContext(): ContextChip[];
  /** The frontmost reader only. Never fall back to a selected library item. */
  currentReader?(): ZoteroRef | null;
  /** The notebook linked to the frontmost paper. A lookup never creates a note. */
  currentPaperNote?(): { open(): Promise<void> } | null;
  /** Resolve a citation to its library and parent paper without opening it. */
  citationRef?(uri: string): ZoteroRef | null;
  onContextChange(cb: () => void): () => void;
  /** `@` mentions: items, collections and annotations matching `query`. */
  search(query: string): Promise<ItemHit[]>;
  chipFor(hit: ItemHit): Promise<ContextChip>;
  /** Chips for what was dropped on the composer: items dragged from the library list, annotations dragged from the reader's sidebar. Empty when it is neither. */
  dropChips(data: DataTransfer): Promise<ContextChip[]>;
  /** Jump to a Zotero URI (`zotero://open-pdf/...`, `zotero://select/...`), or to a ref. */
  open(target: string | ZoteroRef): Promise<void>;
  /** Read a confined raster image from this chat's workspace. Never open arbitrary file URLs. */
  chatImage?(cwd: string, target: string, full: boolean): Promise<string>;
  copyChatImage?(src: string): void;
  openImageWindow?(): Window;
  /**
   * What the agent gets beside the user's chips, never shown: the focused paper's metadata at once, and its full text's
   * file (extracted in the background) if that is ready within 1.5 s of `ready` (the session being up). Never rejects.
   */
  paperContext(chips: ContextChip[], ready: Promise<unknown>): Promise<ContextChip[]>;
  /** Turn the chips into the text the agent reads (item keys, page, selection) plus images. */
  describeContext(chips: ContextChip[]): { text: string; images: { mime: string; data: string }[] };

  getSettings(): PanelSettings;
  setSettings(patch: Partial<PanelSettings>): Promise<void>;
  /** Keys live in the OS keychain, never in prefs. */
  setApiKey(backend: BackendId, key: string | null): Promise<void>;
  hasApiKey(backend: BackendId): Promise<boolean>;

  sessions(): Promise<SavedSession[]>;
  loadEvents(sessionId: string): Promise<ChatEvent[]>;
  appendEvent(session: SavedSession, ev: ChatEvent): Promise<void>;
  /** Remove this question and everything after it only if the saved questions still match the displayed chat. */
  rewindSession(session: SavedSession, userId: string, expectedUsers: readonly string[]): Promise<ChatEvent[]>;
  deleteSession(sessionId: string): Promise<void>;
  /** A user rename: sets the title and locks it against every automatic source. */
  renameSession(sessionId: string, title: string): Promise<void>;
  /** The title of the paper the chips point at (the reader's, else the first item's), clipped for display; null when they name no item. */
  paperTitle(chips: ContextChip[]): string | null;

  /** Delete every saved chat. */
  clearHistory(): Promise<void>;
  /** Hosts with multiple windows notify all panels, including the one that requested the clear. */
  onHistoryClear?(cb: () => void): () => void;
  /** Show the chat folder in the file manager. */
  revealWorkspace(): Promise<void>;
  /** Back to the defaults (keeps API keys and history). */
  resetSettings(): Promise<void>;
  /** `workspace` is the folder new chats run in (the setting, or the default). */
  about(): { version: string; workspace: string };

  doctor(): Promise<DoctorCheck[]>;
  /** The brief and folder for an agent session (the host knows where the CLI and skill are). `cwd` resumes a saved chat in the folder it ran in; omitted, the chat folder setting is used. `backend`: the agent the session is for (its API key), when it is not the chosen one. */
  prepareSession(cwd?: string, backend?: BackendId): Promise<{ cwd: string; brief: string; env: Record<string, string> }>;
  /** A folder picker; null when cancelled. */
  chooseFolder(start?: string): Promise<string | null>;
  /** Zotero's Save dialog for `data` (a diagram's PNG or SVG); writes the file and returns its path, null when cancelled. */
  saveFile(suggestedName: string, data: Uint8Array | string, mime: string): Promise<string | null>;
  /** A Zotero note from an answer or a diagram: a child note of the item the user is on (the open reader's parent, or the selected item), else a standalone note in the current collection. */
  saveNote(note: NoteRequest): Promise<SavedNote>;
  /** An image picker for the background: the picture is downscaled, saved in the plugin's data dir and returned as a data: URL; null when cancelled. */
  chooseImage(): Promise<{ name: string; dataUrl: string } | null>;
  /** The saved background picture as a data: URL, null when there is none. */
  loadImage(): Promise<string | null>;
  removeImage(): Promise<void>;
  /** The shell command that continues a saved chat in a terminal, e.g. `cd "…" && claude --resume ID`; null when the backend has none. */
  resumeCommand(session: SavedSession): string | null;
  /** Zotero's UI locale ("zh-CN"): the panel's language unless the setting names one. */
  locale(): string;
  /** "light" | "dark", and a callback for when Zotero's theme changes. */
  theme(): "light" | "dark";
  onThemeChange(cb: () => void): () => void;
  /** The settings were changed elsewhere (Zotero's Settings pane, another window): reapply them. Not called for this host's own saves. */
  onSettingsChange(cb: () => void): () => void;
}

/** What the settings screen needs, and all that Zotero's Settings pane provides (zotero/settings-host.ts). */
export type SettingsHost = Pick<PanelHost, "getSettings" | "setSettings" | "resetSettings" | "setApiKey" | "hasApiKey" | "clearHistory" | "revealWorkspace"
  | "about" | "chooseFolder" | "chooseImage" | "loadImage" | "removeImage" | "locale" | "theme" | "onThemeChange" | "onSettingsChange" | "skills"> & { runtime: Pick<AgentRuntime, "detect" | "catalog" | "cached"> };

/** The only function the UI layer exports to the bootstrap: render into a shadow root, return a disposer. `runPrompt` runs the prompt or skill pinned to that slot. */
export type MountPanel = (root: ShadowRoot, host: PanelHost) => { dispose(): void; focusComposer(): void; stopDictation(): void; runPrompt(slot: number): void };
