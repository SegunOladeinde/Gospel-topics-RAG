// Feature switches set in the environment (Vercel → Environment Variables).
// NEXT_PUBLIC_ values are fixed when the app is built: change one, then
// redeploy. Pure, so tests/flags.test.mjs can run it with `node --test`.

// "true", "1", "yes" or "on" (any case, spaces ignored) turns a switch on;
// anything else, or unset, leaves it off.
export function flagOn(raw: string | undefined): boolean {
  return ["true", "1", "yes", "on"].includes((raw ?? "").trim().toLowerCase());
}

// The "Email me a sign-in link" option. Off by default: it needs Supabase's
// email template and custom SMTP set up first (see the README).
export const EMAIL_SIGNIN_ENABLED = flagOn(process.env.NEXT_PUBLIC_EMAIL_SIGNIN_ENABLED);
