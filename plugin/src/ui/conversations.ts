// One Chat per active conversation. Switching changes which one owns the panel, never
// which one owns a prompt, an approval request, or a write to the event log.
import type { SavedSession } from "../types.ts";
import { Chat, type ChatDeps } from "./chat.ts";

export class Conversations {
  current: Chat;
  private background = new Map<string, Chat>();
  private closing = new Map<string, Promise<void>>();
  private navigation = 0;
  private disposed = false;
  private deps: ChatDeps & { activityChanged?(s: SavedSession): void };

  constructor(deps: ChatDeps & { activityChanged?(s: SavedSession): void }) {
    this.deps = deps;
    this.current = this.create();
  }

  find(id: string): Chat | undefined {
    return this.current.saved?.id === id ? this.current : this.background.get(id);
  }

  private create(): Chat {
    const d = this.deps;
    const active = () => !this.disposed && this.current === chat;
    let activity: Chat["activity"] = null;
    const chat: Chat = new Chat({
      ...d,
      onChange: () => {
        if (this.disposed) return;
        if (active()) d.onChange();
        const s = chat.saved;
        if (!s || this.find(s.id) !== chat) return;
        const next = chat.activity;
        if (next !== activity) {
          activity = next;
          d.activityChanged?.(s);
        }
        if (!active() && !chat.busy) {
          this.background.delete(s.id);
          this.release(chat);
        }
      },
      turnEnded: (stop) => { if (active()) d.turnEnded(stop); },
      setupFailed: () => { if (active()) d.setupFailed(); },
      sessionChanged: () => { if (active()) d.sessionChanged(); },
      shownChanged: () => { if (active()) d.shownChanged(); },
    });
    return chat;
  }

  /** Resuming this id must wait for its old process to exit and its last save to finish. */
  private release(chat: Chat): void {
    const id = chat.saved?.id;
    const done = chat.dispose();
    if (!id) return;
    this.closing.set(id, done);
    void done.finally(() => { if (this.closing.get(id) === done) this.closing.delete(id); });
  }

  private switchTo(chat: Chat): void {
    const old = this.current;
    this.current = chat;
    if (old.busy && old.saved) this.background.set(old.saved.id, old);
    else this.release(old);
  }

  cancelOpen(): void { this.navigation++; }

  newChat(): void {
    this.cancelOpen();
    this.switchTo(this.create());
  }

  /** A delayed disk read must never override a more recent navigation. */
  async open(s: SavedSession): Promise<boolean> {
    const ticket = ++this.navigation;
    if (this.current.saved?.id === s.id) return true;
    const live = this.background.get(s.id);
    if (live) {
      this.background.delete(s.id);
      this.switchTo(live);
      return true;
    }
    await this.closing.get(s.id);
    if (ticket !== this.navigation) return false;
    // A history row may predate the agent assigning its session id (or a title).
    const latest = (await this.deps.host.sessions().catch(() => [s])).find((x) => x.id === s.id);
    if (!latest || ticket !== this.navigation) return false;
    const chat = this.create();
    await chat.load(latest);
    if (ticket !== this.navigation) { void chat.dispose(); return false; }
    this.switchTo(chat);
    return true;
  }

  /** Called before the store is cleared. Drop buffered deltas before stopping agents. */
  clear(): void {
    this.cancelOpen();
    for (const chat of this.background.values()) { chat.forget(); this.release(chat); }
    this.background.clear();
    if (this.current.saved) { this.current.forget(); this.newChat(); }
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    this.cancelOpen();
    const chats = [this.current, ...this.background.values()];
    this.background.clear();
    await Promise.all([...this.closing.values(), ...chats.map((chat) => chat.dispose())]);
  }
}
