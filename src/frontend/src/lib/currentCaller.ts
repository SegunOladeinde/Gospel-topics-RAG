import { createHash } from "node:crypto";

import { GUEST, callerFor, type Caller } from "./admin";
import { supabaseConfigured } from "./supabase/config";
import { createSupabaseServerClient } from "./supabase/server";

const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");

// Server-side only: who is asking, from the Supabase session cookie.
// auth.getUser() asks Supabase Auth to vouch for the session, so a forged or
// expired cookie counts as a guest. If Supabase can't be reached, the caller
// is treated as a guest rather than failing the request.
export async function getCaller(): Promise<Caller> {
  if (!supabaseConfigured) return GUEST;
  try {
    const supabase = await createSupabaseServerClient();
    const { data, error } = await supabase.auth.getUser();
    if (error || !data.user) return GUEST;
    return callerFor(data.user, process.env.ADMIN_EMAILS, sha256);
  } catch (err) {
    console.error("Could not read the Supabase session", err);
    return GUEST;
  }
}
