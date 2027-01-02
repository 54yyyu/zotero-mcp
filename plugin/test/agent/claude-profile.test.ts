import assert from "node:assert/strict";
import { test } from "node:test";
import { parseClaudeProfile, applyClaudeProfile } from "../../src/agent/claude-profile.ts";
import { usesClaudeProfile } from "../../src/zotero/claude-profile.ts";
import { withDefaults } from "../../src/zotero/defaults.ts";

const vars = { ANTHROPIC_BASE_URL: "https://provider.invalid/anthropic", ANTHROPIC_AUTH_TOKEN: "file-token" };
const model = "provider-v4-flash";

test("Claude CLI profile replaces the entire inherited route including mixed-case overrides", () => {
  const profile = parseClaudeProfile(JSON.stringify({ env: { ...vars, OTHER_SECRET: "ignored" }, model }));
  const env: Record<string, string> = {
    PATH: "original", anthropic_BASE_URL: "https://other.invalid", ANTHROPIC_API_KEY: "keychain",
    Anthropic_AUTH_TOKEN: "terminal", CLAUDE_CODE_USE_VERTEX: "1", CLAUDE_CODE_OAUTH_TOKEN: "login",
    ANTHROPIC_DEFAULT_HAIKU_MODEL: "alias", CLAUDE_CONFIG_DIR: "another-folder",
  };
  applyClaudeProfile(env, profile);
  assert.deepEqual(env, { PATH: "original", ...vars, ANTHROPIC_MODEL: model, ANTHROPIC_DEFAULT_SONNET_MODEL: model,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: model, ANTHROPIC_DEFAULT_OPUS_MODEL: model, CLAUDE_CODE_SUBAGENT_MODEL: model });
  assert.equal(profile.model, model);
});

test("CLI key mode accepts the model from its own env, never from the login shell", () => {
  const profile = parseClaudeProfile(JSON.stringify({ env: {
    ANTHROPIC_BASE_URL: vars.ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY: "api-key", ANTHROPIC_MODEL: model,
  } }));
  assert.equal(profile.model, model);
  assert.equal(profile.env.ANTHROPIC_API_KEY, "api-key");
  assert.equal(profile.env.ANTHROPIC_AUTH_TOKEN, undefined);
});

test("invalid, ambiguous or incomplete profiles fail without including input in errors", () => {
  for (const raw of ["file-token{", JSON.stringify({ env: vars }), ...[
    {}, { ANTHROPIC_AUTH_TOKEN: "file-token" }, { ...vars, ANTHROPIC_API_KEY: "extra" },
    { ...vars, ANTHROPIC_BASE_URL: "http://other.invalid" }, { ...vars, ANTHROPIC_BASE_URL: "https://token@other.invalid" },
    { ...vars, ANTHROPIC_BASE_URL: "https://other.invalid/?secret=x" },
  ].map(env => JSON.stringify({ env, model }))]) {
    assert.throws(() => parseClaudeProfile(raw), (e: Error) => /settings\.json/.test(e.message) && !e.message.includes("file-token"));
  }
});

test("subscription and existing manual API modes do not opt into file credentials", () => {
  const base = withDefaults({});
  assert.equal(usesClaudeProfile({ ...base, claudeProfile: true }), false);
  const keyed = withDefaults({ auth: { ...base.auth, "claude-code": "api-key" } });
  assert.equal(usesClaudeProfile(keyed), false);
  assert.equal(usesClaudeProfile({ ...keyed, claudeProfile: true }), true);
});
