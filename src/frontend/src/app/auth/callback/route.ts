import { NextResponse, type NextRequest } from "next/server";

import { safeNextPath } from "@/lib/admin";
import { createSupabaseServerClient } from "@/lib/supabase/server";

// Where Google sign-in (and a sign-in link opened in the same browser) comes
// back to: swap the one-time code for a session cookie, then go back to the
// app. On failure the app opens the sign-in window with a message.
export async function GET(request: NextRequest) {
  const url = new URL(request.url);
  const next = safeNextPath(url.searchParams.get("next"));
  const code = url.searchParams.get("code");
  if (code) {
    const supabase = await createSupabaseServerClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) return NextResponse.redirect(new URL(next, url.origin));
    console.error("Sign-in callback failed:", error.message);
  }
  return NextResponse.redirect(new URL("/?sign_in=failed", url.origin));
}

