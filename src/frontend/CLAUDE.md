@../../CLAUDE.md

# Frontend (Next.js 16)

* **Layout:** pages in `src/app/` (chat on `/`, plus `/about` and `/privacy`); API routes in `src/app/api/`;
  helpers in `src/lib/`. Next.js 16 names middleware `src/proxy.ts`: it only refreshes the Supabase session.
* **Backend calls:** API routes go through `lib/backendProxy.ts`, which adds `BACKEND_API_KEY`, the
  caller's id and role, and the client IP server-side (`lib/admin.ts`, `buildBackendHeaders`). Never
  forward identity headers from the browser.
* **Answers stream** as server-sent events from `/api/query/stream` (`lib/sse.ts`); past a limit the
  backend replies with a passage search (`mode: "search"`). Chat history stays in `useState` (`app/hooks/useChat.ts`).
* **Footnotes:** `lib/footnotes.ts` turns inline "(Collection: Title)" citations into lettered footnotes
  and lists only the sources the answer cites.
* **Auth:** Supabase Auth with Google (`lib/supabase/`, `app/auth/*`). The sign-in redirect is built from
  `window.location.origin`, so it works on the Vercel address and on the mirror.
* **Mirror:** the Cloudflare Pages mirror rewrites `gospel-topics-rag.vercel.app` to its own address in
  pages. A link that must keep the Vercel address has to be written so the rewrite misses it (see the
  About page). `X-Mirror-Client-IP` is trusted only with a matching `MIRROR_SHARED_SECRET`.
* **Env:** server-only vars have no `NEXT_PUBLIC_` prefix (`BACKEND_URL`, `BACKEND_API_KEY`,
  `ADMIN_EMAILS`, `MIRROR_SHARED_SECRET`). See docs/OPERATIONS.md.
* **Tests:** `npm test` (node --test on `tests/*.test.mjs`; Node strips the TypeScript types) and `npm run lint`.
