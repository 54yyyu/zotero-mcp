import type { CodexQuota } from "../types.ts";
import { t } from "../i18n.ts";
import { errMessage, h } from "./dom.ts";

export class QuotaBar {
  private label = t("quota.label");
  private text = h("span.pick__t", { text: this.label });
  readonly el = h("button.pick.quota", { type: "button", hidden: true, title: this.label,
    "aria-live": "polite", onclick: () => void this.refresh() }, this.text) as HTMLButtonElement;
  private generation = 0;
  private read: () => Promise<CodexQuota>;

  constructor(read: () => Promise<CodexQuota>) { this.read = read; }

  setEnabled(enabled: boolean): void {
    if (enabled === !this.el.hidden) return;
    this.generation++;
    this.el.hidden = !enabled;
    this.el.disabled = false;
    this.text.textContent = this.el.title = this.label;
  }

  private async refresh(): Promise<void> {
    if (this.el.hidden || this.el.disabled) return;
    const generation = this.generation;
    this.el.disabled = true;
    this.el.title = t("common.loading");
    try {
      const { fiveHour, weekly } = await this.read();
      if (generation !== this.generation) return;
      this.text.textContent = `5h ${fiveHour}% · 7d ${weekly}%`;
      this.el.title = `${this.label}: ${this.text.textContent}`;
    } catch (error) {
      if (generation !== this.generation) return;
      this.text.textContent = t("common.tryAgain");
      this.el.title = t("common.failed", { error: errMessage(error) });
    } finally {
      if (generation === this.generation) this.el.disabled = false;
    }
  }
}
