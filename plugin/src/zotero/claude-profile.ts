import type { PanelSettings } from "../types.ts";
import { parseClaudeProfile, type ClaudeProfile } from "../agent/claude-profile.ts";
import { t } from "../i18n.ts";

export const usesClaudeProfile = (s: PanelSettings) => s.claudeProfile === true && s.auth["claude-code"] === "api-key";

export async function readClaudeProfile(s: PanelSettings): Promise<ClaudeProfile | undefined> {
  if (!usesClaudeProfile(s)) return undefined;
  try {
    const home = Services.dirsvc.get("Home", Ci.nsIFile).path;
    return parseClaudeProfile(await IOUtils.readUTF8(PathUtils.join(home, ".claude", "settings.json")));
  } catch {
    throw new Error(t("settings.claudeProfileError"));
  }
}
