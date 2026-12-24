// Who the backend is told is asking, for the API routes. Server-side only:
// ADMIN_EMAILS has no NEXT_PUBLIC_ prefix, so it's never bundled into
// browser code, and nothing the browser sends can make someone an admin.
//
// Kept free of Next.js and Supabase imports so tests/admin.test.mjs can run
// it with plain `node --test`.

// The parts of a Supabase user we rely on (auth.getUser() returns a superset).
export interface AuthUser {
  id: string;
  email?: string | null;
  // Set once the address is proven: the user opened the emailed link, or the
  // sign-in provider (Google) vouched for it.
  email_confirmed_at?: string | null;
}

// The caller as the backend sees it. userId is the Supabase user id; null
// for guests. emailSha256 is a one-way fingerprint of the verified email,
// used once to move a user's chats over from their old (Clerk) account.
export interface Caller {
  userId: string | null;
  isAdmin: boolean;
  emailSha256: string | null;
}

export const GUEST: Caller = { userId: null, isAdmin: false, emailSha256: null };

// "a@x.com, B@Y.com ,," -> {"a@x.com", "b@y.com"}. Unset or blank -> empty.
export function parseAdminEmails(raw: string | undefined): Set<string> {
  return new Set(
    (raw ?? "")
      .split(",")
      .map((email) => email.trim().toLowerCase())
      .filter(Boolean)
  );
}

// The user's email, lowercased, only if it's verified. An unverified address
// could belong to anyone who typed it in, so it never counts for anything.
export function verifiedEmail(user: AuthUser | null | undefined): string | null {
  const email = user?.email?.trim().toLowerCase();
  return email && user?.email_confirmed_at ? email : null;
}

// True only if the user's VERIFIED email is in ADMIN_EMAILS.
export function isAdminUser(user: AuthUser | null | undefined, adminEmailsEnv: string | undefined): boolean {
  const email = verifiedEmail(user);
  return email !== null && parseAdminEmails(adminEmailsEnv).has(email);
}

// The caller for a (possibly absent) signed-in user. sha256 is passed in so
// this stays free of Node-only imports.
export function callerFor(
  user: AuthUser | null | undefined,
  adminEmailsEnv: string | undefined,
  sha256: (text: string) => string
): Caller {
  if (!user?.id) return GUEST;
  const email = verifiedEmail(user);
  return {
    userId: user.id,
    isAdmin: isAdminUser(user, adminEmailsEnv),
    emailSha256: email ? sha256(email) : null,
  };
}

// Compares two strings in time that doesn't depend on where they differ, so
// the mirror secret can't be guessed a character at a time.
export function constantTimeEqual(a: string, b: string): boolean {
  const length = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < length; i++) {
    diff |= (a.charCodeAt(i) || 0) ^ (b.charCodeAt(i) || 0);
  }
  return diff === 0;
}

// The visitor's IP. Through the Cloudflare mirror, Vercel only sees
// Cloudflare's address, so the mirror sends the real one as
// X-Mirror-Client-IP with X-Mirror-Secret. That header is trusted only when
// the secret matches MIRROR_SHARED_SECRET; anyone else's copy is ignored.
export function clientIp(incoming: Headers, mirrorSecret?: string | null): string {
  const mirrored = incoming.get("x-mirror-client-ip")?.trim();
  const sent = incoming.get("x-mirror-secret");
  if (mirrorSecret && mirrored && sent && constantTimeEqual(sent, mirrorSecret)) return mirrored;
  return incoming.get("x-forwarded-for") || incoming.get("x-real-ip") || "unknown-ip";
}

// Headers for the FastAPI backend, built from scratch. Only the client IP is
// taken from the incoming request; any X-User-Id, X-User-Role,
// X-User-Email-Sha256 or X-API-Key the browser sent is dropped. The backend
// trusts these only because they come with the shared API key.
export function buildBackendHeaders(
  incoming: Headers,
  options: {
    apiKey: string;
    userId: string | null;
    isAdmin: boolean;
    emailSha256?: string | null;
    mirrorSecret?: string | null;
  }
): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-API-Key": options.apiKey,
    "X-User-Id": options.userId || "",
    "X-Forwarded-For": clientIp(incoming, options.mirrorSecret),
  };
  if (options.isAdmin && options.userId) {
    headers["X-User-Role"] = "admin";
  }
  if (options.emailSha256 && options.userId) {
    headers["X-User-Email-Sha256"] = options.emailSha256;
  }
  return headers;
}

// Where to go after signing in: only a path on this site, so a crafted link
// can't bounce the user to another site ("//evil.example", "https://...").
export function safeNextPath(next: string | null | undefined): string {
  if (!next || !next.startsWith("/") || next.startsWith("//") || next.startsWith("/\\")) return "/";
  return next;
}
