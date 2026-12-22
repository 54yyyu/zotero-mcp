// No socket, Zotero profile or external resolver. Model Gecko's canonical URI, DNS iterator and channel lifecycle.
import assert from "node:assert/strict";
import { test } from "node:test";
import { browserModules } from "../../src/zotero/browser-mcp.ts";
import { AgentBrowser, BROWSER_TOOLS } from "../../src/zotero/browser.ts";

const a = "https://publisher.test";
const b = "https://accounts.test";
const contextId = 100001;
const publicIPs = ["93.184.216.34", "2606:4700:4700::1111"];

function newURI(spec: string) {
  const u = new URL(spec);
  const scheme = u.protocol.slice(0, -1);
  return {
    scheme, spec: u.href, asciiHost: u.hostname.replace(/^\[|\]$/g, ""), asciiHostPort: u.host,
    schemeIs: (s: string) => scheme === s, userPass: u.username || u.password,
  };
}

function fixture() {
  const prompts: string[] = [], loads: string[] = [], lookups: string[] = [], reads: string[] = [];
  const denied = new Set<string>();
  const answers = new Map<string, string[] | null>();
  let observer: any, progress: any, toggle!: () => void;
  let beforeAnswer = () => {}, active = true, cleanups = 0;
  const unload: (() => void)[] = [];
  const dns = {
    asyncResolve(host: string, _type: number, _flags: number, _info: null, listener: any) {
      lookups.push(host);
      const ips = answers.has(host) ? answers.get(host) : publicIPs;
      let i = 0;
      queueMicrotask(() => {
        beforeAnswer();
        listener.onLookupComplete(null, ips && {
          QueryInterface() { return this; },
          hasMore: () => i < ips.length, getNextAddrAsString: () => ips[i++],
        }, ips ? 0 : 1);
      });
    },
  };
  Object.assign(globalThis, {
    Ci: { nsIDNSService: { RESOLVE_TYPE_DEFAULT: 0 }, nsIDNSAddrRecord: {}, nsIHttpChannel: {},
      nsIWebProgress: {}, nsIContentPolicy: { TYPE_DOCUMENT: 6 } },
    Components: { results: { NS_BINDING_ABORTED: 1 } },
    ChromeUtils: {
      generateQI() {}, registerWindowActor() {}, unregisterWindowActor() {},
      importESModule: () => ({ HttpServer: class {}, NetUtil: { readInputStreamToString() {} } }),
    },
    Zotero: { HTTP: { newCookieContext: () => ({ id: contextId, dispose() { cleanups++; } }) } },
    Services: {
      io: { newURI }, dns, tm: {},
      prompt: { confirm(_owner: unknown, _title: string, message: string) {
        const origin = message.split("\n")[0]!;
        prompts.push(origin);
        return !denied.has(origin);
      } },
      scriptSecurityManager: { createNullPrincipal: (attrs: unknown) => attrs },
      obs: {
        addObserver(o: any, topic: string) { assert.equal(topic, "http-on-modify-request"); observer = o; },
        removeObserver(o: any) { assert.equal(o, observer); observer = undefined; },
      },
      clearData: { deleteDataFromOriginAttributesPattern(attrs: object) { assert.deepEqual(attrs, { userContextId: contextId }); } },
    },
  });
  let id = 0;
  const context = { originAttributes: { userContextId: contextId }, currentWindowGlobal: null as any };
  let link = b;
  function arrive(spec: string) {
    const uri = newURI(spec);
    context.currentWindowGlobal = {
      innerWindowId: ++id, documentURI: uri,
      getActor: () => ({ async sendQuery() {
        reads.push(spec);
        return { text: "fixture", links: [{ href: link, url: link, label: "Next" }] };
      } }),
    };
    progress.onLocationChange({ isTopLevel: true }, null, uri);
  }
  const tab = {
    isRemoteBrowser: true, browsingContext: context, setAttribute() {},
    webProgress: { addProgressListener(p: any) { progress = p; }, removeProgressListener() {} },
    loadURI(uri: any) { loads.push(uri.spec); arrive(uri.spec); },
  };
  const dialog = {
    closed: false, focus() {}, removeEventListener() {},
    addEventListener(name: string, cb: () => void) { if (name === "unload") unload.push(cb); },
    close() { this.closed = true; for (const cb of unload) cb(); },
    document: {
      readyState: "complete", documentURI: "chrome://zotero-agent-browser/content/window.xhtml",
      createXULElement: () => tab,
      getElementById: (name: string) => ({
        append() {}, setAttribute() {},
        addEventListener(_event: string, cb: () => void) { if (name === "control") toggle = cb; },
      }),
    },
  };
  const instance = new AgentBrowser({ setTimeout, clearTimeout, openDialog: () => dialog }, () => {}, key => key);
  const call = (name: string, args = {}) => instance.call(name, args, () => active);
  function request(spec: string, document = true, userContextId = contextId) {
    const events: string[] = [];
    return new Promise<string[]>(resolve => {
      observer.observe({
        QueryInterface() { return this; }, URI: { spec },
        loadInfo: { originAttributes: { userContextId }, externalContentPolicyType: document ? 6 : 3 },
        suspend() { events.push("suspend"); }, cancel() { events.push("cancel"); },
        resume() { events.push("resume"); resolve(events); },
      });
      if (!events.length) resolve(events);
    });
  }
  return {
    prompts, loads, lookups, reads, answers, denied, arrive, call, request, tab,
    navigate: (url: string) => call("navigate", { url }), follow: () => call("follow_link", { index: 1 }),
    link(value: string) { link = value; }, toggle: () => toggle(), expire() { active = false; },
    beforeAnswer(fn: () => void) { beforeAnswer = fn; }, close: () => instance.close(),
    disposed: () => !observer && cleanups === 1,
  };
}

test("reject local services, non-web schemes and non-public literals before consent, DNS or window creation", async () => {
  const f = fixture();
  for (const url of [
    "file:///tmp/test", "zotero://select", "javascript:void(0)", "https://user:password@publisher.test",
    "http://localhost:23119", "http://foo.LOCALHOST.", "http://printer", "http://printer.local", "http://host.docker.internal",
    "http://127.0.0.1:23119", "http://127.1", "http://2130706433", "http://0x7f000001", "http://0177.0.0.1",
    "http://0.0.0.0", "http://10.0.0.1", "http://172.31.0.10", "http://192.168.1.2", "http://169.254.169.254",
    "http://100.64.0.1", "http://198.18.0.1", "http://224.0.0.1", "http://[::]", "http://[::1]",
    "http://[fd12::1]", "http://[fe80::1]", "http://[::ffff:127.0.0.1]", "http://[64:ff9b::7f00:1]",
    "http://[2001:db8::1]", "http://[2002:7f00:1::]", "http://[ff02::1]",
  ]) await assert.rejects(f.navigate(url), /HTTP|public web/, url);
  assert.deepEqual([f.prompts, f.loads, f.lookups], [[], [], []]);
});

test("fail closed on missing, empty, private and mixed A/AAAA answers, even for approved sites", async () => {
  const f = fixture();
  for (const ips of [null, [], ["10.1.2.3"], ["::1"], [...publicIPs, "192.168.0.2"], [...publicIPs, "fc00::1"]]) {
    f.answers.set("publisher.test", ips);
    await assert.rejects(f.navigate(a), /public web/);
  }
  assert.deepEqual(f.loads, []);
  f.answers.clear();
  await f.navigate(a);
  f.answers.set("publisher.test", ["127.0.0.1"]);
  await assert.rejects(f.call("read_page"), /public web/);
  assert.deepEqual(f.reads, []);
  f.close();
});

test("public IPv4 and IPv6 literals keep distinct origins without a second DNS interpretation", async () => {
  const f = fixture();
  const origins = ["https://93.184.216.34", "https://[2606:4700:4700::1111]:8443"];
  for (const origin of origins) await f.navigate(origin + "/");
  assert.deepEqual(f.prompts, origins);
  assert.deepEqual(f.lookups, []);
  assert.equal(f.loads.length, 2);
  f.close();
});

test("remember allow and deny per origin, do not show path or query, and recheck every followed link", async () => {
  const f = fixture();
  await f.navigate("https://Publisher.test:443/paper?code=fixture#fragment");
  await f.navigate(a + "/second");
  f.denied.add(b);
  await f.call("read_page");
  await assert.rejects(f.follow(), /declined/);
  await assert.rejects(f.navigate(b + "/another"), /declined/);
  assert.ok(!f.lookups.includes("accounts.test"), "a refused URL was sent to DNS");
  f.link("http://127.0.0.1:23119");
  await f.call("read_page");
  await assert.rejects(f.follow(), /public web/);
  await f.navigate(a + ":8443");
  await f.navigate("http://publisher.test");
  assert.deepEqual(f.prompts, [a, b, a + ":8443", "http://publisher.test"]);
  assert.equal(f.loads.length, 4);
  f.close();
});

test("guard redirects and private subresources before sending, leave other contexts alone and unregister on close", async () => {
  const f = fixture();
  await f.navigate(a);
  const blocked = ["suspend", "cancel", "resume"];
  const allowed = ["suspend", "resume"];
  f.denied.add(b);
  assert.deepEqual(await f.request("http://127.0.0.1:23119", true, 0), []);
  assert.deepEqual(await f.request("http://127.0.0.1:23119"), blocked);
  assert.deepEqual(await f.request("http://[::1]", false), blocked);
  assert.deepEqual(await f.request(b), blocked);
  assert.deepEqual(await f.request("https://cdn.test/i", false), allowed);
  f.answers.set("cdn.test", ["::1"]);
  assert.deepEqual(await f.request("https://cdn.test/i", false), blocked);
  assert.deepEqual(await f.request("https://redirect.test/"), allowed);
  f.beforeAnswer(f.expire);
  assert.deepEqual(await f.request(a), blocked);
  assert.deepEqual(await f.request("https://late.test/"), blocked);
  assert.deepEqual(f.prompts, [a, b, "https://redirect.test"]);
  f.beforeAnswer(f.close);
  assert.deepEqual(await f.request(a, false), blocked);
  assert.ok(f.disposed());
});

test("manual sign-in grants no cross-site read permission and invalidates earlier link indices", async () => {
  const f = fixture();
  await f.navigate(a);
  await f.call("read_page");
  await f.call("hand_off");
  await assert.rejects(f.call("read_page"), /user has control/);
  assert.deepEqual(await f.request(b), ["suspend", "resume"]);
  f.arrive(b);
  assert.deepEqual(f.prompts, [a]);
  f.toggle();
  f.denied.add(b);
  await assert.rejects(f.follow(), /unavailable/);
  await assert.rejects(f.call("read_page"), /declined/);
  f.arrive("http://localhost:23119");
  await assert.rejects(f.call("read_page"), /public web/);
  assert.deepEqual(f.reads, [a + "/"]);
  assert.deepEqual(f.prompts, [a, b]);
  f.close();
});

test("do not reuse a stale link, a cancelled turn or a mismatched cookie context across asynchronous checks", async () => {
  const f = fixture();
  await f.navigate(a);
  await f.call("read_page");
  f.beforeAnswer(() => f.arrive(a + "/moved"));
  await assert.rejects(f.follow(), /page changed/);
  f.beforeAnswer(f.expire);
  await assert.rejects(f.navigate(b), /active chat turn/);
  assert.equal(f.loads.length, 1);
  f.close();
  const bad = fixture();
  bad.tab.browsingContext.originAttributes.userContextId = 0;
  await assert.rejects(bad.navigate(a), /isolate/);
  assert.deepEqual(bad.loads, []);
  assert.ok(bad.disposed());
});

test("all four tools advertise their effects; missing Gecko dependencies disable browser support", () => {
  assert.deepEqual(BROWSER_TOOLS.map(t => [t.name, t.annotations.readOnlyHint, t.annotations.openWorldHint]), [
    ["navigate", false, true], ["read_page", true, true], ["follow_link", false, true], ["hand_off", false, false],
  ]);
  fixture();
  assert.ok(browserModules());
  Services.dns = undefined;
  assert.equal(browserModules(), undefined);
  fixture();
  Ci.nsIContentPolicy = undefined;
  assert.equal(browserModules(), undefined);
  fixture();
  ChromeUtils.importESModule = () => { throw new Error("module moved"); };
  assert.equal(browserModules(), undefined);
  fixture();
  ChromeUtils.importESModule = () => ({ HttpServer: class {}, NetUtil: {} });
  assert.equal(browserModules(), undefined);
  fixture();
  Zotero.HTTP = undefined;
  assert.equal(browserModules(), undefined);
});
