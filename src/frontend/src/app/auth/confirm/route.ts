import type { EmailOtpType } from "@supabase/supabase-js";
import { NextResponse, type NextRequest } from "next/server";

import { safeNextPath } from "@/lib/admin";
import { createSupabaseServerClient } from "@/lib/supabase/server";

const EMAIL_LINK_TYPES: EmailOtpType[] = ["magiclink", "email", "signup"];

// The emailed sign-in link (Supabase's magic link email template points
// here with a token_hash). It works on any device, unlike a code exchange,
// which needs the browser the link was requested from.
export async function GET(request: NextRequest) {
  const url = new URL(request.url);
  const next = safeNextPath(url.searchParams.get("next"));
  const tokenHash = url.searchParams.get("token_hash");
  const type = url.searchParams.get("type") as EmailOtpType | null;
  if (tokenHash && type && EMAIL_LINK_TYPES.includes(type)) {
    const supabase = await createSupabaseServerClient();
    const { error } = await supabase.auth.verifyOtp({ token_hash: tokenHash, type });
    if (!error) return NextResponse.redirect(new URL(next, url.origin));
    console.error("Sign-in link failed:", error.message);
  }
  // Supabase's default email template: the link comes back with a code,
  // which only works in the browser that asked for the link.
  const code = url.searchParams.get("code");
  if (code) {
    const supabase = await createSupabaseServerClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) return NextResponse.redirect(new URL(next, url.origin));
    console.error("Sign-in link (code) failed:", error.message);
  }
  return NextResponse.redirect(new URL("/?sign_in=expired", url.origin));
}
