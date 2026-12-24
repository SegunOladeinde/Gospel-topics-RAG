// Cloudflare Pages mirror of the Gospel Study Companion (advanced mode: this
// file handles every request), for networks that can't reach the vercel.app
// address. Every request goes to the Vercel site unchanged; anything in the
// response that points back at the Vercel address (redirects, cookies, links
// in pages) is rewritten to the mirror's address, so visitors never leave it.
//
// Vercel only sees Cloudflare's address, so the visitor's real IP goes along
// as X-Mirror-Client-IP with X-Mirror-Secret (MIRROR_SHARED_SECRET, a Pages
// secret). The app trusts that IP only when the secret matches, which keeps
// the guest limit per visitor.

export const UPSTREAM_HOST = "gospel-topics-rag.vercel.app";
const UPSTREAM = `https://${UPSTREAM_HOST}`;

// Response types whose text may contain the Vercel address: pages, React
// server payloads, JSON and XML. Scripts, styles, images and streams such as
// answers (text/event-stream) pass through untouched; rewriting large script
// bundles would use up the free plan's CPU time for no gain.
const REWRITE_TYPES = /^(text\/html|text\/plain|text\/x-component|application\/(json|manifest\+json|xml)|text\/xml)/i;

export default {
  async fetch(request, env = {}) {
    const incoming = new URL(request.url);
    const mirrorOrigin = incoming.origin;
    const target = new URL(incoming.pathname + incoming.search, UPSTREAM);
    const headers = upstreamHeaders(request.headers, mirrorOrigin, env.MIRROR_SHARED_SECRET);

    const upstream = await fetch(target, {
      method: request.method,
      headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      redirect: "manual",
    });

    const out = new Headers(upstream.headers);
    const location = out.get("location");
    if (location) out.set("location", rewriteText(location, mirrorOrigin, incoming.host));

    // Cookies: drop a Domain that names the Vercel host, so they stay on this one.
    const cookies = upstream.headers.getSetCookie ? upstream.headers.getSetCookie() : [];
    if (cookies.length) {
      out.delete("set-cookie");
      for (const cookie of cookies) out.append("set-cookie", rewriteCookie(cookie));
    }

    const type = out.get("content-type") || "";
    let body = upstream.body;
    if (body && REWRITE_TYPES.test(type) && !/event-stream/i.test(type)) {
      body = body
        .pipeThrough(new TextDecoderStream())
        .pipeThrough(replaceStream(UPSTREAM, mirrorOrigin, UPSTREAM_HOST, incoming.host))
        .pipeThrough(new TextEncoderStream());
      out.delete("content-length");
      out.delete("etag");
    }
    return new Response(body, { status: upstream.status, statusText: upstream.statusText, headers: out });
  },
};

// The headers sent on to Vercel. Any X-Mirror-* header from the visitor is
// dropped, so only this mirror can set them.
export function upstreamHeaders(original, mirrorOrigin, secret) {
  const headers = new Headers(original);
  for (const name of [...headers.keys()]) {
    if (name.toLowerCase().startsWith("x-mirror-")) headers.delete(name);
  }
  // Same-origin checks on the Vercel side expect its own address.
  for (const name of ["origin", "referer"]) {
    const value = headers.get(name);
    if (value) headers.set(name, value.split(mirrorOrigin).join(UPSTREAM));
  }
  headers.delete("host");
  const ip = original.get("cf-connecting-ip");
  if (secret && ip) {
    headers.set("x-mirror-client-ip", ip);
    headers.set("x-mirror-secret", secret);
  }
  return headers;
}

export function rewriteText(text, mirrorOrigin, mirrorHost) {
  return text.split(UPSTREAM).join(mirrorOrigin).split(UPSTREAM_HOST).join(mirrorHost);
}

export function rewriteCookie(cookie) {
  return cookie.replace(/;\s*domain=[^;]*/gi, (match) =>
    match.toLowerCase().includes(UPSTREAM_HOST) ? "" : match,
  );
}

// Replaces text across chunk boundaries without waiting for the whole body:
// each chunk is passed on at once except a short tail that could be the
// start of a match.
export function replaceStream(fromOrigin, toOrigin, fromHost, toHost) {
  const keep = Math.max(fromOrigin.length, fromHost.length) - 1;
  let carry = "";
  const swap = (text) => text.split(fromOrigin).join(toOrigin).split(fromHost).join(toHost);
  return new TransformStream({
    transform(chunk, controller) {
      const text = carry + chunk;
      if (text.length <= keep) {
        carry = text;
        return;
      }
      let cut = text.length - keep;
      // Never split inside a match: move the cut back before any partial one.
      const start = Math.max(0, cut - keep);
      for (const needle of [fromOrigin, fromHost]) {
        let at = text.indexOf(needle, start);
        while (at !== -1 && at < cut) {
          if (at + needle.length > cut) cut = at;
          at = text.indexOf(needle, at + 1);
        }
      }
      controller.enqueue(swap(text.slice(0, cut)));
      carry = text.slice(cut);
    },
    flush(controller) {
      if (carry) controller.enqueue(swap(carry));
    },
  });
}
