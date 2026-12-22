// Bundle src/ into dist/ and zip it as the installable .xpi.
//   node scripts/build.mjs            -> dist/<slug>.xpi
//   node scripts/build.mjs --dev      -> unminified, readable stack traces (the dev harness uses this)
import { build, transform } from "esbuild";
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { STYLES } from "../src/ui/styles.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dev = process.argv.includes("--dev");
const addon = JSON.parse(readFileSync(join(root, "addon.json"), "utf8"));
const out = join(root, "dist", "addon");

rmSync(join(root, "dist"), { recursive: true, force: true });
mkdirSync(out, { recursive: true });

// Zotero 10 refuses a manifest without applications.zotero.update_url.
writeFileSync(join(out, "manifest.json"), JSON.stringify({
  manifest_version: 2,
  name: addon.name,
  version: addon.version,
  description: addon.description,
  homepage_url: addon.homepage,
  icons: { 48: "assets/logo.svg", 96: "assets/logo.svg" }, // one SVG that follows the light/dark scheme: the same mark as the panel
  applications: { zotero: { id: addon.id, update_url: addon.updateUrl, strict_min_version: addon.minZotero, strict_max_version: addon.maxZotero } },
}, null, 2));

for (const f of ["bootstrap.js", "prefpane.xhtml", "prefpane.js", "LICENSE"]) cpSync(join(root, f), join(out, f));
cpSync(join(root, "assets"), join(out, "assets"), { recursive: true });
cpSync(join(root, "browser"), join(out, "browser"), { recursive: true });

// Scripts are IIFEs (Gecko's subscript loader takes no module syntax). Load the panel and browser on demand.
const common = { bundle: true, format: "iife", target: "firefox140", platform: "neutral", mainFields: ["module", "main"], legalComments: "none", charset: "utf8", minify: !dev || !!process.env.ZMC_MINIFY, define: { "process.env.NODE_ENV": '"production"', __TEST_HOOKS__: String(dev) } };
await build({ ...common, entryPoints: [join(root, "src", "zotero", "plugin.ts")], outfile: join(out, "plugin.js"), globalName: "ZoteroChat" });
// The shadow-root stylesheet is a JS string. Let esbuild parse it as CSS so release builds
// can drop comments and formatting without changing the order of the rules.
const compactPanelStyles = {
  name: "compact-panel-styles",
  setup(builder) {
    builder.onLoad({ filter: /[/\\]ui[/\\]styles\.ts$/ }, async () => {
      const { code, warnings } = await transform(STYLES, {
        loader: "css", minifyWhitespace: true, legalComments: "none", charset: "utf8",
      });
      return { contents: `export const STYLES = ${JSON.stringify(code)};`, warnings };
    });
  },
};
await build({
  ...common, entryPoints: [join(root, "src", "zotero", "panel.ts")], outfile: join(out, "panel.js"), globalName: "ZoteroChatPanel",
  plugins: common.minify ? [compactPanelStyles] : [],
});
await build({ ...common, entryPoints: [join(root, "src", "zotero", "browser-mcp.ts")], outfile: join(out, "browser.js"), globalName: "ZoteroAgentBrowser" });

const xpi = join(root, "dist", `${addon.slug}.xpi`);
execFileSync("zip", ["-q", "-r", xpi, "."], { cwd: out });
console.log(`built ${xpi}`);
