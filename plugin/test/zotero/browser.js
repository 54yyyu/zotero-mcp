// The installed XPI, real Gecko and a mock ACP bridge. All pages and credentials are fixtures.
async function main({ plugin, win, Zotero, Services, waitFor, log }) {
  const expect = (ok, message) => { if (!ok) throw new Error(message); };
  const { HttpServer } = win.ChromeUtils.importESModule("chrome://remote/content/server/httpd.sys.mjs");
  const { classes: Cc, interfaces: Ci } = win.Components;
  const overrides = Cc["@mozilla.org/network/native-dns-override;1"].getService(Ci.nsINativeDNSResolverOverride);
  const hosts = ["publisher.test", "second.test"];
  // Only this test's subscript sees public DNS answers for the two fixtures. Gecko itself routes the
  // .test names to the local HTTP server. No production setting or build flag permits private addresses.
  const dns = {
    asyncResolve(host, ...args) {
      return Services.dns.asyncResolve(hosts.includes(host) ? "93.184.216.34" : host, ...args);
    },
  };
  const { clearData, io, obs, prompt, scriptSecurityManager, tm, uuid } = Services;
  const scope = {
    Zotero, ChromeUtils: win.ChromeUtils, Components: win.Components, Cc, Ci,
    Services: { clearData, dns, io, obs, prompt, scriptSecurityManager, tm, uuid },
  };
  const site = new HttpServer();
  site.start(-1);
  const port = site.identity.primaryPort;
  const base = "http://" + hosts[0] + ":" + port;
  const other = "http://" + hosts[1] + ":" + port;
  const local = "http://127.0.0.1:" + port;
  let privateHits = 0;
  site.registerPathHandler("/private", () => { privateHits++; });
  site.registerPathHandler("/jump", (_req, res) => {
    res.setStatusLine("1.1", 302, "Found");
    res.setHeader("Location", other + "/next", false);
  });
  const html = (body) => (_req, res) => {
    res.setHeader("Content-Type", "text/html; charset=utf-8", false);
    res.write("<!doctype html>" + body);
  };
  site.registerPathHandler("/", html(
    '<title>Publisher fixture</title><p>Guest article &#26085;&#26412;&#35486;</p>' +
    '<img src="' + local + '/private">' +
    '<nav style="visibility:hidden"><a href="/collapsed">Collapsed menu</a></nav>' +
    '<a href="/login?state=remove-me#secret">Sign in</a>' +
    '<a style="opacity:0" href="/transparent">Transparent link</a>'
  ));
  site.registerPathHandler("/login", html('<a style="display:block;padding:20px" href="/signed-in">Sign in to fixture</a><input type="password" value="fixture-password">'));
  site.registerPathHandler("/signed-in", (_req, res) => {
    res.setStatusLine("1.1", 302, "Found");
    res.setHeader("Set-Cookie", "account=fixture; Path=/; HttpOnly", false);
    res.setHeader("Location", "/article?code=remove-me", false);
  });
  site.registerPathHandler("/article", (req, res) => {
    const signedIn = req.hasHeader("Cookie") && req.getHeader("Cookie").includes("account=fixture");
    html(signedIn ? '<title>Article</title><p>Signed-in article</p><a href="/next">Next page</a>' : "<p>Guest view</p>")(req, res);
  });
  site.registerPathHandler("/next", html("<p>Second page</p>"));
  const { host } = plugin.panel(win);
  const sessions = new Set();
  async function start(backend = "claude-code") {
    const opts = await host.prepareSession(undefined, backend);
    const session = await host.runtime.start({ backend, ...opts, env: { ...opts.env, ...(backend === "pi" ? { MOCK_VARIANT: "pi" } : {}) } });
    sessions.add(session);
    return session;
  }
  async function run(session, calls) {
    let answer = "";
    const off = session.on((event) => { if (event.t === "text") answer += event.delta; });
    try {
      await session.prompt({ text: "SCENARIO:browser " + JSON.stringify(calls) });
      return JSON.parse(answer);
    } finally {
      off();
    }
  }
  const window = () => Services.wm.getMostRecentWindow("zotero:agent-browser");
  let consent = false;
  let prompts = 0;
  const observer = {
    observe(subject, topic) {
      if (topic !== "domwindowopened") return;
      subject.addEventListener("load", () => {
        const doc = subject.document;
        const dialog = doc.querySelector("dialog");
        if (doc.documentURI !== "chrome://global/content/commonDialog.xhtml" || !dialog) return;
        prompts++;
        dialog.getButton(consent ? "accept" : "cancel").click();
      }, { once: true });
    },
  };
  Services.ww.registerNotification(observer);
  try {
    for (const host of hosts) {
      overrides.addIPOverride(host, "127.0.0.1");
      site.identity.add("http", host, port);
    }
    const off = await start();
    expect(await run(off, [["connect"]]) === null, "Browser was offered with the setting off");
    await off.close();
    await host.setSettings({ browser: true, uiLanguage: "en" });
    const unsupported = await start("pi");
    expect(await run(unsupported, [["connect"]]) === null, "Browser was offered without ACP HTTP support");
    await unsupported.close();

    // First use the normal bundle loader and Gecko DNS. Even after consent, the fixture's
    // loopback answer must block navigation before opening a window or touching the server.
    consent = true;
    const privateSite = await start();
    const [privateResult] = await run(privateSite, [["navigate", { url: base + "/private" }]]);
    expect(privateResult.error?.includes("public web") && prompts === 1 && !window() && privateHits === 0,
      "A hostname resolving to loopback passed the native browser checks");
    await privateSite.close();

    // Model a public DNS answer for the remaining scenarios without permitting loopback in the plugin.
    Services.scriptloader.loadSubScript(plugin.init.rootURI + "browser.js", scope);
    plugin.browserModule = scope.ZoteroAgentBrowser;
    consent = false;
    prompts = 0;
    const denied = await start();
    const deniedResult = await run(denied, [["navigate", { url: base }], ["navigate", { url: base }]]);
    expect(deniedResult.every((r) => r.error?.includes("declined")) && prompts === 1 && !window(), "Declining browsing did not stop it");
    await denied.close();
    consent = true;

    const session = await start();
    log("connecting browser");
    const first = await run(session, [["connect"], ["navigate", { url: "file:///tmp/private" }],
      ["navigate", { url: local + "/private" }], ["navigate", { url: base }], ["read_page"]]);
    const [connection, blocked, loopback, opened, page] = first;
    expect(connection.init.result?.protocolVersion === "2025-11-25" && connection.initialized === 202 && connection.tools?.length === 4, "MCP handshake failed");
    expect(connection.tools.every(t => t.readOnlyHint === (t.name === "read_page")), "Missing or incorrect tool annotations");
    expect(loopback.error?.includes("public web") && prompts === 2, "Private navigation was offered or allowed");
    expect(connection.untrusted === 403 && connection.anonymous === 403, "Loopback endpoint accepted an untrusted request");
    expect(blocked.error?.includes("HTTP") && opened.status === "navigating", "URL validation or navigation failed: " + JSON.stringify([blocked, opened]));
    expect(page.text?.includes("Guest article 日本語"), "Rendered text missing: " + JSON.stringify(page));
    expect(page.links?.length === 1 && page.links[0].index === 1 && page.links[0].url === base + "/login",
      "Expected only the visible sign-in link at index 1: " + JSON.stringify(page.links));
    const browserWindow = window();
    const browser = browserWindow.document.querySelector("browser");
    const contextId = browser.browsingContext.originAttributes.userContextId;
    expect(contextId > 0 && browser.isRemoteBrowser, "Expected a remote browser with an isolated cookie context");

    log("following link and handing off");
    const [followed, login, handoff, read, navigate] = await run(session, [
      ["follow_link", { index: 1 }], ["read_page"], ["hand_off"], ["read_page"], ["navigate", { url: base }],
    ]);
    expect(followed.status === "navigating" && login.status === "login_required" && !JSON.stringify(login).includes("fixture-password"), "Sign-in page was readable or missing");
    expect(handoff.status === "user_control" && [read, navigate].every((r) => r.error?.includes("user has control")), "Agent retained control during handoff");
    const control = browserWindow.document.getElementById("control");
    const address = browserWindow.document.getElementById("address");
    expect(control.getAttribute("label") === "Return control to agent", "Handoff is not visible in the browser");
    const rect = browser.getBoundingClientRect();
    // Gecko 153 moved mouse synthesis from nsIDOMWindowUtils to Window.
    for (const type of ["mousedown", "mouseup"]) {
      if (typeof browserWindow.synthesizeMouseEvent === "function") {
        browserWindow.synthesizeMouseEvent(type, rect.x + 30, rect.y + 30, { button: 0, clickCount: 1 });
      } else {
        browserWindow.windowUtils.sendMouseEvent(type, rect.x + 30, rect.y + 30, 0, 1, 0);
      }
    }
    await waitFor(() => address.value.startsWith(base + "/article"), "user sign-in redirect");
    control.click();
    const [stale, article] = await run(session, [["follow_link", { index: 1 }], ["read_page"]]);
    expect(stale.error?.includes("unavailable"), "A link from the pre-handoff page could still be followed");
    expect(article.url === base + "/article" && article.text?.includes("Signed-in article") && window() === browserWindow, "Agent did not resume in the authenticated tab");
    expect(Services.cookies.getCookiesFromHost(hosts[0], { userContextId: contextId }).some((cookie) => cookie.name === "account"), "Fixture never received an authenticated cookie");
    const [, next] = await run(session, [["follow_link", { index: 1 }], ["read_page"]]);
    expect(next.text?.includes("Second page"), "Agent could not follow a link after handoff");
    expect(prompts === 2, "Same-origin navigation asked again");
    const [, redirected] = await run(session, [["navigate", { url: base + "/jump" }], ["read_page"]]);
    expect(prompts === 3 && redirected.url === other + "/next", "A cross-site redirect did not ask for its own permission");
    expect(privateHits === 0, "A private navigation or subresource reached the fixture");

    await session.close();
    await waitFor(() => browserWindow.closed, "browser closes with the chat");
    expect(!Services.cookies.getCookiesFromHost(hosts[0], { userContextId: contextId }).some((cookie) => cookie.name === "account"), "Cookie survived browser close");
    const resumed = await host.runtime.start({ backend: "claude-code", ...await host.prepareSession(), resumeSessionId: session.sessionId });
    sessions.add(resumed);
    const [, guest] = await run(resumed, [["navigate", { url: base + "/article" }], ["read_page"]]);
    expect(guest.text?.includes("Guest view"), "Resumed chat did not get a clean browser");
    const resumedWindow = window();
    await host.setSettings({ browser: false });
    await waitFor(() => resumedWindow.closed, "browser closes when disabled");
    return { rendered: true, httpAuth: true, handoff: true, cookieIsolation: true, perSite: true, privateDNSBlocked: true, privateHits, closed: true };
  } finally {
    Services.ww.unregisterNotification(observer);
    for (const session of sessions) await session.close();
    for (const host of hosts) overrides.clearHostOverride(host);
    await site.stop();
  }
}
