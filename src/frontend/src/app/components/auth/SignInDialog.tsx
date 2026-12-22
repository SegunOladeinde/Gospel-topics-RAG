"use client";
import { CircleAlert, MailCheck, X } from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";

import { APP_NAME } from "@/lib/brand";
import { EMAIL_SIGNIN_ENABLED } from "@/lib/flags";
import { supabaseBrowser } from "@/lib/supabase/browser";

// Why the window opened, when it isn't just the Sign in button.
export type SignInNotice = "guest_limit" | "failed" | "expired";

const NOTICES: Record<SignInNotice, string> = {
  guest_limit: "You've used your free question. Sign in to keep asking.",
  failed: "That sign-in didn't finish. Please try again.",
  expired: "That sign-in link has expired or was already used. Ask for a new one below.",
};

// Supabase's error for too many emails or attempts, in plain words.
function friendlyError(message: string): string {
  if (/rate limit|too many|security purposes/i.test(message)) {
    return "Too many sign-in emails were sent just now. Please wait a minute and try again.";
  }
  if (/invalid.*email|email.*invalid/i.test(message)) return "That email address doesn't look right.";
  return "Sign-in isn't working right now. Please try again in a moment.";
}

function GoogleMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">
      <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
      <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
      <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
      <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
    </svg>
  );
}

interface Props {
  open: boolean;
  notice?: SignInNotice;
  onClose: () => void;
}

// The sign-in window: Google, and (when NEXT_PUBLIC_EMAIL_SIGNIN_ENABLED is
// on) a link sent by email, with no password.
// A native <dialog>: it keeps focus inside, closes on Escape and makes the
// page behind it inert.
export function SignInDialog({ open, notice, onClose }: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState<"google" | "email" | null>(null);
  const [sentTo, setSentTo] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setError(null);
      setBusy(null);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const here = () => window.location.pathname + window.location.search;

  const continueWithGoogle = async () => {
    const supabase = supabaseBrowser();
    if (!supabase) return setError(friendlyError(""));
    setBusy("google");
    setError(null);
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(here())}` },
    });
    // On success the browser is already leaving for Google.
    if (error) {
      setBusy(null);
      setError(friendlyError(error.message));
    }
  };

  const emailLink = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const supabase = supabaseBrowser();
    const address = email.trim();
    if (!supabase) return setError(friendlyError(""));
    if (!address) return;
    setBusy("email");
    setError(null);
    const { error } = await supabase.auth.signInWithOtp({
      email: address,
      options: { emailRedirectTo: `${window.location.origin}/auth/confirm`, shouldCreateUser: true },
    });
    setBusy(null);
    if (error) setError(friendlyError(error.message));
    else setSentTo(address);
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onClose={onClose}
      // A click on the backdrop (the dialog element itself, outside the card) closes it.
      onClick={(e) => e.target === e.currentTarget && onClose()}
      className="m-auto w-[calc(100%-24px)] max-w-[420px] rounded-lg border border-rule bg-leaf p-0 text-ink
        backdrop:bg-[#23211C]/55 dark:backdrop:bg-black/65"
    >
      <div className="relative px-6 pb-6 pt-7 sm:px-8 sm:pb-8">
        <button
          type="button"
          onClick={onClose}
          aria-label="Close"
          className="absolute right-2 top-2 inline-flex h-11 w-11 items-center justify-center rounded-md text-ink-soft hover:bg-paper-deep hover:text-ink"
        >
          <X size={18} aria-hidden="true" />
        </button>

        {sentTo ? (
          <div role="status">
            <MailCheck size={26} className="text-blue" aria-hidden="true" />
            <h2 id={titleId} className="mt-3 font-serif text-[24px] font-semibold leading-tight">
              Check your email
            </h2>
            <p className="mt-3 text-[16px] leading-relaxed text-ink-soft">
              We sent a sign-in link to <strong className="font-semibold text-ink">{sentTo}</strong>. Open it to finish
              signing in. It works on any device.
            </p>
            <p className="mt-3 text-[15px] leading-relaxed text-ink-soft">
              Nothing there after a minute? Check your spam folder.
            </p>
            <button
              type="button"
              onClick={() => setSentTo(null)}
              className="mt-5 min-h-11 text-[15px] font-semibold text-blue underline underline-offset-4 hover:no-underline"
            >
              Use a different email
            </button>
          </div>
        ) : (
          <>
            <h2 id={titleId} className="pr-8 font-serif text-[24px] font-semibold leading-tight">
              Sign in to {APP_NAME}
            </h2>
            <p className="mt-2 text-[16px] leading-relaxed text-ink-soft">Keep your chats and get 7 AI answers a day.</p>

            {notice && (
              <p className="mt-4 border-l-[3px] border-gilt bg-paper px-3 py-2 font-serif text-[15px] italic leading-snug">
                {NOTICES[notice]}
              </p>
            )}

            <button
              type="button"
              // First focus on the main action, not Close (and not the email
              // box, which would pop up a phone's keyboard).
              autoFocus
              onClick={continueWithGoogle}
              disabled={busy !== null}
              className="mt-6 flex min-h-12 w-full items-center justify-center gap-3 rounded-md border border-ink-soft bg-paper px-4
                text-[16px] font-semibold text-ink hover:bg-paper-deep disabled:cursor-wait disabled:opacity-60"
            >
              <GoogleMark />
              {busy === "google" ? "Opening Google…" : "Continue with Google"}
            </button>

            {EMAIL_SIGNIN_ENABLED ? (
              <>
                <div className="my-5 flex items-center gap-3 text-[14px] text-ink-soft" aria-hidden="true">
                  <span className="h-px flex-1 bg-rule" />
                  <span className="font-serif italic">or</span>
                  <span className="h-px flex-1 bg-rule" />
                </div>

                <form onSubmit={emailLink} noValidate={false}>
                  <label htmlFor={`${titleId}-email`} className="block text-[15px] font-semibold">
                    Email
                  </label>
                  <input
                    id={`${titleId}-email`}
                    type="email"
                    required
                    autoComplete="email"
                    inputMode="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@example.com"
                    className="mt-1.5 min-h-12 w-full rounded-md border border-ink-soft bg-paper px-3.5 text-[17px] text-ink
                      placeholder:text-ink-soft focus:border-blue focus:outline-none focus:ring-1 focus:ring-blue"
                  />
                  <button
                    type="submit"
                    disabled={busy !== null}
                    className="mt-3 flex min-h-12 w-full items-center justify-center rounded-md bg-blue px-4 text-[16px] font-semibold
                      text-paper hover:opacity-90 disabled:cursor-wait disabled:opacity-60"
                  >
                    {busy === "email" ? "Sending…" : "Email me a sign-in link"}
                  </button>
                </form>
                <p className="mt-3 text-[14px] leading-relaxed text-ink-soft">
                  No password needed. New here? The link creates your account.
                </p>
              </>
            ) : (
              <p className="mt-4 text-[14px] leading-relaxed text-ink-soft">
                New here? Continuing with Google creates your account.
              </p>
            )}
          </>
        )}

        {error && (
          <p role="alert" className="mt-4 flex items-start gap-2 text-[15px] leading-snug text-error">
            <CircleAlert size={18} className="mt-0.5 shrink-0" aria-hidden="true" />
            {error}
          </p>
        )}
      </div>
    </dialog>
  );
}
