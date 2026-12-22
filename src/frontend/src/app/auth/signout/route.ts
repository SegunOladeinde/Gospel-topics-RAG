import { NextResponse } from "next/server";

import { createSupabaseServerClient } from "@/lib/supabase/server";

// Signs out on the server too, so the session cookies are cleared in the
// response (the browser client also signs out; this covers its cookies).
// POST only, so a link or an image on another site can't sign anyone out.
export async function POST() {
  const supabase = await createSupabaseServerClient();
  await supabase.auth.signOut({ scope: "local" }).catch(() => {});
  return NextResponse.json({ ok: true }, { headers: { "Cache-Control": "no-store" } });
}
