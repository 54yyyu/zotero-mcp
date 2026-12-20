// The preview page: the panel over a FakeHost. URL parameters pick the scenario:
//   ?theme=dark  &doctor=ok|zotero-api|write-access|cli|node|backend|many
//   &ctx=item|selection|area|none  &speed=0  &stress=1  &nohistory=1  &welcome=1
//   &pi=big (pi lists 418 models)  &backend=pi  &agents=many (5 built-in and 6 custom agents in the model picker)
//   &lang=de-DE (Zotero's locale: the panel's language)
//   &look={"glass":false,"background":"dawn",...}  (an appearance laid over the default)  &image=1 (a saved background picture)
// `window.__zmc` exposes the host's `sim` and the panel handle to Playwright.
import { mountPanel } from "../src/ui/index.ts";
import { FakeHost } from "../src/ui/fake-host.ts";
import type { DoctorMode } from "../src/ui/fake-host.ts";
import { MANY_AGENTS } from "../src/ui/fake-catalog.ts";
import { Pickers, type AgentChoice, type Choices } from "../src/ui/pickers.ts";

const q = new URLSearchParams(location.search);
const host = new FakeHost({
  theme: q.get("theme") === "dark" ? "dark" : "light",
  doctor: (q.get("doctor") as DoctorMode | null) ?? "ok",
  context: (q.get("ctx") as "item" | "selection" | "area" | "none" | null) ?? "item",
  speed: q.has("speed") ? Number(q.get("speed")) : 18,
  catalogDelay: q.has("catalogDelay") ? Number(q.get("catalogDelay")) : undefined,
  stress: q.has("stress"),
  noHistory: q.has("nohistory"),
  welcome: q.has("welcome"),
  bigPi: q.get("pi") === "big",
  ...(q.has("lang") ? { locale: q.get("lang")! } : {}),
});
if (q.has("backend")) void host.setSettings({ backend: q.get("backend") as "pi" });
if (q.has("image")) host.sim.image = host.sim.pickImage?.dataUrl ?? null; // a picture saved by an earlier session
if (q.has("look")) void host.setSettings({ appearance: { ...host.getSettings().appearance, ...JSON.parse(q.get("look")!) } });
if (q.get("agents") === "many") {
  // The panel lists only the built-in agents, so the picker gets the profiles laid over what it is shown.
  const set = Pickers.prototype.set;
  Pickers.prototype.set = function (this: Pickers, c: Choices) {
    const own = c.agents.map((a) => (a.id === "custom" ? { ...a, available: true } : a));
    set.call(this, { ...c, agents: [...own, ...(MANY_AGENTS as AgentChoice[])] });
  };
}
const mount = document.getElementById("host") as HTMLElement;
const shadow = mount.attachShadow({ mode: "open" });
const panel = mountPanel(shadow, host);
mount.addEventListener("zmc-close", () => { mount.dataset.closed = "1"; });
(window as unknown as { __zmc: unknown }).__zmc = { host, sim: host.sim, panel, shadow };
