# Cloudflare Pages mirror

The Gospel Study Companion at **https://gospel-study-companion.pages.dev**, for networks
(several in Nigeria) where `gospel-topics-rag.vercel.app` times out or is reset.

`public/_worker.js` (Pages advanced mode) handles every request: it forwards the request
(any path, method, headers and body) to the Vercel site and returns the response as it
comes. Anything that points back at the Vercel address is rewritten to the mirror's:

- `Location` headers on redirects (for example after Google sign-in);
- a cookie `Domain` that names the Vercel host;
- the address inside pages, React server payloads, JSON and XML, streamed chunk by chunk.

Answers (`text/event-stream`), scripts, styles and images pass through untouched, so
answers still stream word by word.

## Guest limit

Vercel only sees Cloudflare's address, so the mirror sends the visitor's real IP
(`CF-Connecting-IP`) as `X-Mirror-Client-IP` with `X-Mirror-Secret`, and drops any
`X-Mirror-*` header the visitor sent. The app (`src/frontend/src/lib/admin.ts`) uses that
IP only when the secret matches its `MIRROR_SHARED_SECRET`; otherwise it ignores both
headers. The same secret is set on this Pages project (production) and in Vercel.

## Deploy and test

```bash
cd infra/cloudflare-pages
node --test test/                       # unit tests
npx wrangler login                      # once, in the browser
npx wrangler pages deploy public --project-name gospel-study-companion --branch main
npx wrangler pages secret put MIRROR_SHARED_SECRET --project-name gospel-study-companion
```

To change the secret, set the new value here and in Vercel (then redeploy Vercel). Until
both match, the mirror's guests share one guest allowance; nothing else breaks.

## Limits (free plan)

- Requests that run `_worker.js` count toward the account's 100,000 Workers requests a
  day (shared by every Worker on the account, reset at 00:00 UTC). A page load is several
  requests.
- 10 ms of CPU per request; waiting for Vercel doesn't count, which is why scripts aren't
  rewritten.

## Sign-in

Supabase must allow `https://gospel-study-companion.pages.dev/**` as a redirect URL, and
the Google OAuth client must list `https://gospel-study-companion.pages.dev` as an
authorized JavaScript origin. The app builds the sign-in redirect from the address in the
browser. If `*.supabase.co` or Google is blocked on a network, sign-in fails there, but
questions as a guest still work.
