"use client";
import type { User } from "@supabase/supabase-js";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import { supabaseBrowser } from "@/lib/supabase/browser";
import { supabaseConfigured } from "@/lib/supabase/config";

import { SignInDialog, type SignInNotice } from "./SignInDialog";

interface AuthState {
  // undefined while the session is being read, null when signed out.
  user: User | null | undefined;
  isLoaded: boolean;
  openSignIn: (notice?: SignInNotice) => void;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function useAuth(): AuthState {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("useAuth must be used inside <AuthProvider>");
  return auth;
}

// What a failed sign-in link sends back (see app/auth/*/route.ts).
function noticeFromUrl(): SignInNotice | null {
  const reason = new URLSearchParams(window.location.search).get("sign_in");
  if (reason !== "failed" && reason !== "expired") return null;
  // Tidy the address bar so a reload doesn't show the message again.
  const url = new URL(window.location.href);
  url.searchParams.delete("sign_in");
  window.history.replaceState(null, "", url.pathname + url.search + url.hash);
  return reason;
}

// The signed-in user for the whole app, kept current as they sign in or out
// (in this tab or another), and the sign-in window.
export function AuthProvider({ children }: { children: React.ReactNode }) {
  // Without a Supabase project everyone is a guest, known from the start.
  const [user, setUser] = useState<User | null | undefined>(supabaseConfigured ? undefined : null);
  const [dialog, setDialog] = useState<{ open: boolean; notice?: SignInNotice }>({ open: false });

  useEffect(() => {
    const supabase = supabaseBrowser();
    if (!supabase) return;
    let cancelled = false;
    supabase.auth.getUser().then(({ data }) => {
      if (cancelled) return;
      setUser(data.user ?? null);
      // Back from a sign-in link that didn't work: say so in the sign-in window.
      const notice = noticeFromUrl();
      if (notice && !data.user) setDialog({ open: true, notice });
    });
    const { data } = supabase.auth.onAuthStateChange((_event, session) => {
      setUser(session?.user ?? null);
    });
    return () => {
      cancelled = true;
      data.subscription.unsubscribe();
    };
  }, []);

  const openSignIn = useCallback((notice?: SignInNotice) => setDialog({ open: true, notice }), []);

  const signOut = useCallback(async () => {
    await supabaseBrowser()?.auth.signOut({ scope: "local" });
    // And on the server, so its session cookies are cleared too.
    await fetch("/auth/signout", { method: "POST" }).catch(() => {});
    setUser(null);
  }, []);

  const value = useMemo(
    () => ({ user, isLoaded: user !== undefined, openSignIn, signOut }),
    [user, openSignIn, signOut]
  );

  return (
    <AuthContext.Provider value={value}>
      {children}
      <SignInDialog
        open={dialog.open && !user}
        notice={dialog.notice}
        onClose={() => setDialog({ open: false })}
      />
    </AuthContext.Provider>
  );
}
