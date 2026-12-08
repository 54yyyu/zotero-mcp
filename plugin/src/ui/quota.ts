import type { CodexQuota, CodexQuotaWindow } from "../types.ts";
import { language, t } from "../i18n.ts";
import { errMessage, h } from "./dom.ts";

export class QuotaBar {
  readonly el = h("button.quota", { type: "button", hidden: true, "aria-live": "polite", onclick: () => void this.refresh() }) as HTMLButtonElement;
  private enabled = false;
  private generation = 0;
  private loading = false;
  private snapshot: CodexQuota | null = null;
  private error: string | null = null;
  private read: () => Promise<CodexQuota>;

  constructor(read: () => Promise<CodexQuota>) {
    this.read = read;
  }

  setEnabled(enabled: boolean): void {
    if (enabled === this.enabled) return;
    this.enabled = enabled;
    this.snapshot = null;
    this.error = null;
    void this.refresh();
  }

  async refresh(): Promise<void> {
    const generation = ++this.generation;
    if (!this.enabled) {
      this.loading = false;
      this.paint();
      return;
    }
    this.loading = true;
    this.paint();
    try {
      const snapshot = await this.read();
      if (generation !== this.generation) return;
      this.snapshot = snapshot;
      this.error = null;
    } catch (error) {
      if (generation !== this.generation) return;
      this.snapshot = null;
      this.error = errMessage(error);
    } finally {
      if (generation === this.generation) {
        this.loading = false;
        this.paint();
      }
    }
  }

  private paint(): void {
    this.el.hidden = !this.enabled;
    if (!this.enabled) {
      this.el.textContent = "";
      this.el.title = "";
      this.el.removeAttribute("aria-label");
      return;
    }
    this.el.disabled = this.loading;
    if (this.loading && !this.snapshot) {
      this.el.textContent = "…";
      this.el.title = t("common.loading");
      this.el.setAttribute("aria-label", t("common.loading"));
      return;
    }
    if (this.error) {
      const failed = t("common.failed", { error: this.error });
      this.el.textContent = t("quota.unavailable");
      this.el.title = `${failed}\n${t("quota.refresh")}`;
      this.el.setAttribute("aria-label", `${failed}. ${t("quota.refresh")}`);
      return;
    }
    if (!this.snapshot) {
      this.el.textContent = "";
      this.el.title = "";
      return;
    }
    const five = this.snapshot.windows.find((quota) => quota.window === "5h")!;
    const weekly = this.snapshot.windows.find((quota) => quota.window === "weekly")!;
    const compact = t("quota.compact", {
      five: t("quota.fiveShort"), fivePct: five.remainingPercent,
      week: t("quota.weekShort"), weekPct: weekly.remainingPercent,
    });
    this.el.textContent = compact;
    this.el.title = ["Codex", ...this.snapshot.windows.map((quota) => this.detail(quota)), t("quota.refresh")].join("\n");
    this.el.setAttribute("aria-label", `${compact}. ${t("quota.refresh")}`);
  }

  private detail(quota: CodexQuotaWindow): string {
    const label = t(quota.window === "5h" ? "quota.fiveHours" : "quota.weekly");
    const left = t("quota.left", { pct: quota.remainingPercent });
    const reset = quota.resetAt
      ? ` · ${t("quota.reset", { time: new Intl.DateTimeFormat(language(), { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(quota.resetAt) })}`
      : quota.remainingPercent === 100 ? ` · ${t("quota.unused")}` : "";
    return `${label}: ${left}${reset}`;
  }
}
