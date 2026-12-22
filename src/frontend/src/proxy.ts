/**
 * Keeps the Supabase sign-in session fresh (Next.js 16 names middleware
 * `proxy.ts`). Supabase sessions are short-lived access tokens plus a refresh
 * token in cookies; asking Supabase for the user here refreshes an expiring
 * token and writes the new cookies onto the response, so pages and API
 * routes always see a valid session. Every route stays public: the API
 * routes decide for themselves what a guest may do.
 */
import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

import { SUPABASE_PUBLISHABLE_KEY, SUPABASE_URL, supabaseConfigured } from "@/lib/supabase/config";

export async function proxy(request: NextRequest) {
  let response = NextResponse.next({ request });
  if (!supabaseConfigured) return response;

  const supabase = createServerClient(SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, {
    cookies: {
      getAll: () => request.cookies.getAll(),
      setAll: (cookiesToSet) => {
        for (const { name, value } of cookiesToSet) request.cookies.set(name, value);
        response = NextResponse.next({ request });
        for (const { name, value, options } of cookiesToSet) response.cookies.set(name, value, options);
      },
    },
  });
  // Refreshes the session if needed. Nothing may run between creating the
  // client and this call, or a refreshed session could be lost.
  try {
    await supabase.auth.getUser();
  } catch (err) {
    console.error("Could not refresh the Supabase session", err);
  }
  return response;
}

export const config = {
  matcher: [
    // Everything except Next.js internals and static files.
    "/((?!_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico|woff2?|txt|webmanifest)$).*)",
  ],
};
