// Check the same canonical nsIURI that Gecko will load. Never use the displayed link label as a target.
export class BrowserError extends Error {}

const DENIED = "Only public web addresses are allowed in Zotero Browser.";
const TOPIC = "http-on-modify-request";

// Inputs come from Gecko's URI and A/AAAA parsers, not raw user strings.
// Conservatively exclude special-use networks, including IPv4 transition addresses.
function publicAddress(ip: string): boolean {
  if (ip.includes(":")) {
    // Global unicast 2000::/3, excluding IETF assignments, documentation and 6to4.
    const prefix = /^([23][\da-f]{3}):([\da-f]{0,4}):/i.exec(ip);
    if (!prefix) return false;
    const first = parseInt(prefix[1]!, 16), second = parseInt(prefix[2] || "0", 16);
    return !(first === 0x2001 && (second < 0x200 || second === 0xdb8)
      || first === 0x2002 || first === 0x3ffe || first === 0x3fff && second < 0x1000);
  }
  const parts = ip.split(".").map(Number);
  if (parts.length !== 4 || parts.some(n => !Number.isInteger(n) || n < 0 || n > 255) || parts.join(".") !== ip) return false;
  const [a, b, c] = parts as [number, number, number, number];
  return !(a === 0 || a === 10 || a === 127 || a >= 224
    || a === 100 && b >= 64 && b < 128
    || a === 169 && b === 254
    || a === 172 && b >= 16 && b < 32
    || a === 192 && (b === 0 && (c === 0 || c === 2) || b === 88 && c === 99 || b === 168)
    || a === 198 && (b === 18 || b === 19 || b === 51 && c === 100)
    || a === 203 && b === 0 && c === 113);
}

export function webURI(value: unknown): any {
  if (typeof value === "string" && value.length <= 4096 && !/[\u0000-\u001f\u007f]/.test(value)) {
    try {
      const uri = Services.io.newURI(value);
      if ((uri.schemeIs("https") || uri.schemeIs("http")) && uri.asciiHost && uri.asciiHostPort && !uri.userPass) return uri;
    } catch { /* invalid URL */ }
  }
  throw new BrowserError("Use an absolute HTTP or HTTPS URL without credentials.");
}

/** Validate literals first, ask about the ASCII origin only, then check every available A/AAAA answer.
 * Never resolve a name for an agent navigation that the user has declined. */
export async function checkDestination(win: any, uri: any, attrs: object, consent?: (origin: string) => void): Promise<void> {
  const host = uri.asciiHost.toLowerCase().replace(/\.$/, "");
  const literal = host.includes(":") || /^[\d.]+$/.test(host);
  if (literal) {
    if (!publicAddress(host)) throw new BrowserError(DENIED);
  } else if (!host.includes(".") || /(^|\.)(localhost|localdomain|local|internal|lan|home|arpa|onion|invalid|0x[\da-f]+|\d+)$/.test(host)) {
    throw new BrowserError(DENIED);
  }
  consent?.(uri.scheme + "://" + uri.asciiHostPort);
  if (literal) return;
  let request: any;
  let timer: number | undefined;
  try {
    await new Promise<void>((resolve, reject) => {
      timer = win.setTimeout(() => {
        reject();
        request?.cancel(Components.results.NS_BINDING_ABORTED);
      }, 5000);
      request = Services.dns.asyncResolve(uri.asciiHost, Ci.nsIDNSService.RESOLVE_TYPE_DEFAULT, 0, null, {
        onLookupComplete(_request: any, record: any, status: number) {
          try {
            if (status !== 0) return reject();
            const answers = record.QueryInterface(Ci.nsIDNSAddrRecord);
            if (!answers.hasMore()) return reject();
            while (answers.hasMore()) {
              if (!publicAddress(answers.getNextAddrAsString())) return reject();
            }
            resolve();
          } catch { reject(); }
        },
      }, Services.tm.currentThread, attrs);
    });
  } catch {
    throw new BrowserError(DENIED);
  } finally {
    if (timer !== undefined) win.clearTimeout(timer);
  }
}

/** Includes redirects and subresources. Only this private cookie context may be suspended or cancelled. */
export function guardRequests(id: number, check: (uri: any, attrs: object, document: boolean) => Promise<void>): () => void {
  const observer = {
    observe(subject: any) {
      const channel = subject.QueryInterface(Ci.nsIHttpChannel);
      const info = channel.loadInfo;
      const attrs = info.originAttributes;
      if (attrs.userContextId !== id) return;
      const cancel = () => channel.cancel(Components.results.NS_BINDING_ABORTED);
      try {
        channel.suspend();
      } catch {
        cancel();
        return;
      }
      void (async () => {
        try {
          const type = info.externalContentPolicyType;
          if (typeof type !== "number") throw new BrowserError(DENIED);
          await check(webURI(channel.URI.spec), attrs, type === Ci.nsIContentPolicy.TYPE_DOCUMENT);
        } catch {
          cancel();
        } finally {
          channel.resume();
        }
      })().catch(() => {}); // the owner can close the channel while DNS is pending
    },
  };
  Services.obs.addObserver(observer, TOPIC);
  return () => Services.obs.removeObserver(observer, TOPIC);
}
