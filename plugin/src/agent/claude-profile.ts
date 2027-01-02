import { t } from "../i18n.ts";

export type ClaudeProfile = { model: string; env: Record<string, string> };

// The login shell, Zotero keychain and CLI file may belong to three different providers.
// Treat the CLI endpoint, model and credential as one unit. Never echo parser errors or values.
export function parseClaudeProfile(raw: string): ClaudeProfile {
  try {
    const cfg = JSON.parse(raw.replace(/^\uFEFF/, ""));
    const vars = cfg.env;
    const field = (v: unknown) => typeof v === "string" ? v.trim() : "";
    const address = field(vars.ANTHROPIC_BASE_URL);
    const model = field(vars.ANTHROPIC_MODEL) || field(cfg.model);
    const token = field(vars.ANTHROPIC_AUTH_TOKEN);
    const key = field(vars.ANTHROPIC_API_KEY);
    if (/^https:\/\/[a-z0-9.-]+(?::\d+)?(?:\/[a-z0-9._~/-]*)?$/i.test(address)
      && /^[a-z0-9][a-z0-9._:/-]*$/i.test(model) && !!token !== !!key && !/[\s\0]/.test(token || key)) {
      return { model, env: {
        ANTHROPIC_BASE_URL: address,
        ...(token ? { ANTHROPIC_AUTH_TOKEN: token } : { ANTHROPIC_API_KEY: key }),
        ANTHROPIC_MODEL: model, ANTHROPIC_DEFAULT_OPUS_MODEL: model,
        ANTHROPIC_DEFAULT_SONNET_MODEL: model, ANTHROPIC_DEFAULT_HAIKU_MODEL: model,
        CLAUDE_CODE_SUBAGENT_MODEL: model,
      } };
    }
  } catch { /* The JSON parser may quote part of the credential. */ }
  throw new Error(t("settings.claudeProfileError"));
}

export function applyClaudeProfile(env: Record<string, string>, profile: ClaudeProfile): void {
  for (const k of Object.keys(env)) {
    if (/^(ANTHROPIC_|CLAUDE_CONFIG_DIR$|CLAUDE_CODE_(USE_|OAUTH_|SUBAGENT_MODEL|API_KEY|PROVIDER|CUSTOM_MODEL))/i.test(k)) delete env[k];
  }
  Object.assign(env, profile.env);
}
