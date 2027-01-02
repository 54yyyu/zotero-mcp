// PanelHost: what ui/ gets. This is the only place that knows both the UI's needs and Zotero's APIs.
import type { AgentRuntime, BackendId, Catalog, ContextChip, PanelHost, Spawner } from "../types.ts";
import { createDictation } from "./dictation.ts";
import { chatImage, copyChatImage } from "./chat-image.ts";
import { BACKENDS, CALLOUT_GUIDE, DRAWING_GUIDE, FORMAT_GUIDE, TOOL_SHEET, buildBrief, catalogOf, createRuntime, dirnameOf, isNative, prepareWorkspace, resumeCommand } from "../agent/index.ts";
import { ContextTracker, refOf, stripBidi } from "./context.ts";
import { describeContext } from "./describe.ts";
import { dropChips } from "./drop.ts";
import { pickFiles, stageImages } from "./attachment-io.ts";
import { extractPDF, sideSources } from "./file-input.ts";
import { createDoctor, findCli } from "./doctor.ts";
import * as keychain from "./keychain.ts";
import { currentPaperNote, saveNote } from "./note.ts";
import { PREFIX } from "./settings.ts";
import { polishNote } from "./note-polish.ts";
import { askSide } from "./side-question.ts";
import { prepareAgyText } from "./agy-text.ts";
import { readClaudeProfile, usesClaudeProfile } from "./claude-profile.ts";
import { pageChip, pageHit } from "./page.ts";
import { createPapers } from "./paper.ts";
import { openTarget, parseZoteroURI } from "./open.ts";
import { chipForHit, search } from "./search.ts";
import { createGeckoSpawner } from "./spawn-gecko.ts";
import { createSettingsHost, type SettingsHostOptions } from "./settings-host.ts";
import { t } from "../i18n.ts";

export interface HostBundle {
  host: PanelHost;
  spawner: Spawner;
  dictation?: ReturnType<typeof createDictation>;
  context: ContextTracker;
  /** chooseImage without the picker: the in-Zotero test imports a file through it. */
  importImage(path: string): Promise<{ name: string; dataUrl: string }>;
  /** The user is about to write (the composer has focus): start preparing the focused PDF's text. */
  prefetchPaper(): void;
  /** A catalog this panel has read, for Zotero's Settings pane, which must not start an agent to show one. */
  knownCatalog(b: BackendId): Catalog | undefined;
  dispose(): void;
}

export function createHost(opts: SettingsHostOptions & { id: string }): HostBundle {
  const { win, dataDir } = opts;
  const sh = createSettingsHost(opts);
  const { settings, store, images, skills, chatFolder, defaultFolder } = sh;
  const spawner = createGeckoSpawner();
  const dictation = spawner.windows ? createDictation(spawner) : undefined;
  const context = new ContextTracker(opts.id);
  context.start(win);
  const base = createRuntime({ spawner, bridgeDir: PathUtils.join(dataDir, "bridges"), customAgent: () => settings().customAgent,
    claudeProfile: () => readClaudeProfile(settings()) });
  const known = new Map<BackendId, Catalog>();
  // What each backend offers (models, modes, efforts), as its sessions said, kept across runs: the pickers show it when
  // the panel opens without an agent being started to ask. A bridge of another version is asked again (by the first chat).
  const catalogFile = PathUtils.join(dataDir, "catalogs.json");
  const bridgeOf = (b: BackendId): string => (b === "custom" || isNative(BACKENDS[b]) ? "" : BACKENDS[b].version);
  type Kept = Record<string, { bridge: string; catalog: Catalog } | undefined>;
  let kept: Promise<Kept> | null = null;
  const readKept = () => (kept ??= IOUtils.readUTF8(catalogFile).then((text: string) => (JSON.parse(text) ?? {}) as Kept).catch(() => ({} as Kept)));
  async function remember(b: BackendId, catalog: Catalog): Promise<void> {
    known.set(b, catalog);
    if (b === "custom") return; // its command may change with every save: never kept
    const all = await readKept();
    const next = { bridge: bridgeOf(b), catalog };
    if (JSON.stringify(all[b]) === JSON.stringify(next)) return;
    all[b] = next;
    await IOUtils.makeDirectory(dataDir, { createAncestors: true, ignoreExisting: true });
    await IOUtils.writeUTF8(catalogFile, JSON.stringify(all), { tmpPath: `${catalogFile}.tmp` });
  }
  // Wherever zotero-cli is, the agent's shell must find it: its folder goes on the agent's PATH.
  const runtime: AgentRuntime = {
    ...base,
    catalog: (b) => base.catalog(b).then((c) => { void remember(b, c).catch((e) => Zotero.logError(e)); return c; }),
    async cached(b) {
      if (b === "custom") return undefined;
      const hit = known.get(b);
      if (hit) return hit;
      const k = (await readKept())[b];
      if (!k || k.bridge !== bridgeOf(b) || !Array.isArray(k.catalog?.models)) return undefined;
      known.set(b, k.catalog);
      return k.catalog;
    },
    async start(o) {
      const cli = await findCli(spawner, await spawner.baseEnv());
      const session = await base.start(cli ? { ...o, path: [dirnameOf(cli), ...(o.path ?? [])] } : o);
      // A chat's session has just said what the backend offers.
      if (!o.locked && !o.ephemeral) void remember(o.backend, catalogOf(session, o, known.get(o.backend))).catch((e) => Zotero.logError(e));
      return session;
    },
  };
  const check = createDoctor({ win, spawner, runtime, settings });
  // Agent folders whose zotero-cli skill this run has already brought up to date (`folder`, then where zotero-cli is).
  const prepared = new Set<string>();
  const doctor = () => { prepared.clear(); return check(); };
  const papers = createPapers({ dataDir, defaultFolder, chatFolder });
  // The context settings decide what the tracker hands over, wherever they were changed.
  const offSettings = sh.host.onSettingsChange(() => context.refresh());
  // Zotero can notify about the new item before the notebook key is saved. Refresh all open panels then.
  const notebookPrefs = PREFIX + "notebooks.";
  const notebookObserver = { observe: () => context.refresh() };
  Services.prefs.addObserver(notebookPrefs, notebookObserver);

  async function lockedOptions(
    b: BackendId, auth: "subscription" | "api-key", keyLogin: boolean | undefined, folder: "side-question" | "note-polish",
  ) {
    if (auth === "subscription" && keyLogin) return null;
    const env: Record<string, string> = {};
    const name = keychain.API_KEY_ENV[b];
    if (auth === "api-key" && name && !(b === "claude-code" && usesClaudeProfile(settings()))) {
      const key = await keychain.getApiKey(b);
      if (!key) return null;
      env[name] = key;
    }
    const cwd = PathUtils.join(dataDir, folder);
    await IOUtils.makeDirectory(cwd, { createAncestors: true, ignoreExisting: true });
    if (b === "antigravity") await prepareAgyText(cwd);
    return { runtime: base, spawner, cwd, auth, env,
      stageImages: (files: NonNullable<ContextChip["image"]>[]) => stageImages(win, files) };
  }

  const host: PanelHost = {
    ...sh.host,
    ...(dictation ? { dictate: dictation.dictate } : {}),
    runtime,
    currentReader() {
      const item = context.activeReader(win)?._item;
      return item ? refOf(item) : null;
    },
    currentPaperNote: () => currentPaperNote(win, context),
    citationRef(uri) {
      const ref = parseZoteroURI(uri);
      const key = ref?.attachmentKey ?? ref?.itemKey;
      if (!ref || !key) return null;
      const item = Zotero.Items.getByLibraryAndKey(ref.libraryID, key);
      return item ? refOf(item) : ref;
    },
    currentContext() {
      const s = settings();
      if (!s.followFocus) return [];
      return context.current(win)
        .filter((c) => s.attachSelection || c.kind !== "selection")
        .map((c) => (c.kind === "area" && !s.attachAreas ? { ...c, image: undefined } : c));
    },
    onContextChange: (cb) => context.on(cb),
    async search(q) {
      const reader = context.activeReader(win);
      const page = reader ? pageHit(reader, q) : null;
      const hits = await search(win, q, reader?._item ?? null);
      return page ? [page, ...hits] : hits;
    },
    async chipFor(hit) {
      if (hit.kind === "page") return pageChip(win, context.activeReader(win), hit);
      let text: string | undefined;
      if (hit.kind === "annotation" && hit.ref.annotationKey) {
        const a = Zotero.Items.getByLibraryAndKey(hit.ref.libraryID, hit.ref.annotationKey);
        text = a?.annotationText || a?.annotationComment || undefined;
      }
      return chipForHit(hit, text);
    },
    open: (target) => openTarget(win, target),
    chatImage: (cwd, target, full) => chatImage(cwd, target, full, win),
    copyChatImage,
    openImageWindow: () => win.openDialog("about:blank", "_blank", "chrome,dialog=no,resizable,centerscreen,width=820,height=700"),
    openSideWindow: () => win.openDialog("about:blank", "_blank", "chrome,dialog=no,resizable,centerscreen,width=480,height=610"),
    askSide: (request, signal) => askSide(request, signal, !!spawner.windows, () =>
      lockedOptions(request.backend, settings().auth[request.backend] ?? "subscription", request.keyLogin, "side-question")),
    dropChips: (data) => dropChips(context, data),
    pickFiles, extractPDF, sideSources,
    paperContext: (chips, ready) => papers.context(chips, ready),
    describeContext: (chips: ContextChip[]) => describeContext(chips),

    async setSettings(patch) { await sh.host.setSettings(patch); context.refresh(); },
    async resetSettings() { await sh.host.resetSettings(); context.refresh(); },

    sessions: () => store.sessions(),
    onHistoryClear(cb) {
      opts.history.listeners.add(cb);
      return () => opts.history.listeners.delete(cb);
    },
    loadEvents: (id) => store.loadEvents(id),
    appendEvent: (s, ev) => store.appendEvent(s, ev),
    rewindSession: (s, userId, expectedUsers) => store.rewindSession(s, userId, expectedUsers),
    deleteSession: (id) => store.deleteSession(id),
    renameSession: (id, title) => store.renameSession(id, title),
    paperTitle(chips: ContextChip[]): string | null {
      // The same resolution describe.ts gives the <zotero-context> block: the open reader's paper, else the first item chip.
      const ref = chips.find((c) => c.kind === "reader" && c.ref.itemKey)?.ref ?? chips.find((c) => c.kind === "item" && c.ref.itemKey)?.ref;
      if (!ref?.itemKey) return null;
      const item = Zotero.Items.getByLibraryAndKey(ref.libraryID, ref.itemKey);
      const title = item ? stripBidi(String(item.getDisplayTitle() ?? "")) : "";
      return title || null;
    },
    async saveFile(name, data, mime) {
      const fp = Cc["@mozilla.org/filepicker;1"].createInstance(Ci.nsIFilePicker);
      const ext = /\.([a-z0-9]{1,5})$/i.exec(name)?.[1]?.toLowerCase() ?? "";
      fp.init(win.browsingContext, t("common.save"), Ci.nsIFilePicker.modeSave);
      fp.defaultString = name;
      if (ext) { fp.appendFilter(`${ext.toUpperCase()} (${mime})`, `*.${ext}`); fp.defaultExtension = ext; }
      const result: number = await new Promise((r) => fp.open(r));
      if (result !== Ci.nsIFilePicker.returnOK && result !== Ci.nsIFilePicker.returnReplace) return null;
      let path: string = fp.file.path;
      if (ext && !path.toLowerCase().endsWith(`.${ext}`)) path += `.${ext}`;
      if (typeof data === "string") await IOUtils.writeUTF8(path, data);
      else await IOUtils.write(path, data);
      return path;
    },
    saveNote(note) {
      const s = settings();
      return saveNote(win, context, note, async (choice, markdown) => {
        const b = choice.backend;
        const options = await lockedOptions(b, s.auth[b] ?? "subscription", choice.keyLogin, "note-polish");
        return options ? polishNote(options, choice, markdown) : null;
      });
    },
    resumeCommand: (s) => resumeCommand(s.backend, s.cwd, s.agentSessionId),

    doctor,
    async prepareSession(resumeIn, backend) {
      const env = await spawner.baseEnv();
      const zoteroCli = await findCli(spawner, env);
      // A chat being resumed runs in the folder it started in; agents look a session up by its folder.
      const dir = resumeIn || chatFolder();
      // The installer is a Python start per call, and every new chat is a session: it runs once per folder and Zotero
      // run (a newer zotero-cli's skill arrives with the next start, or with Recheck), unless the skill is not there.
      const done = `${dir}\n${zoteroCli ?? ""}`;
      let cwd = dir;
      if (!prepared.has(done) || !(await IOUtils.exists(PathUtils.join(dir, ".claude", "skills", "zotero-cli", "SKILL.md")).catch(() => false))) {
        cwd = await prepareWorkspace(spawner, dir, { ...(zoteroCli ? { zoteroCli } : {}), refresh: dir === defaultFolder() });
        prepared.add(done);
      }
      const s = settings();
      const b = backend ?? s.backend;
      // The skills that are on go into the agent's folder (Claude and Codex also find them there by themselves).
      await skills.sync(cwd, (await skills.host.list()).filter((k) => !s.skills?.[k.name]?.off).map((k) => k.name)).catch((e) => Zotero.logError(e));
      const key = s.auth[b] === "api-key" && !(b === "claude-code" && usesClaudeProfile(s)) ? await keychain.getApiKey(b) : null;
      const varName = keychain.API_KEY_ENV[b];
      return { cwd, brief: `${buildBrief()}\n\n${TOOL_SHEET}\n\n${DRAWING_GUIDE}\n\n${CALLOUT_GUIDE}\n\n${FORMAT_GUIDE}`, env: key && varName ? { [varName]: key } : {} };
    },
  };
  return { host, spawner, dictation, context, prefetchPaper: () => papers.prefetch(host.currentContext()), importImage: images.importImage, knownCatalog: (b) => b === "custom" ? undefined : known.get(b), dispose: () => {
    Services.prefs.removeObserver(notebookPrefs, notebookObserver);
    dictation?.close(); offSettings(); sh.dispose(); context.stop();
  } };
}
