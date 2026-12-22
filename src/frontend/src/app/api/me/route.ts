import { NextResponse } from "next/server";

import { getCaller } from "@/lib/currentCaller";

// Tells the UI whether to show the admin badge. Display only: the real check
// happens again in /api/query on every question.
export async function GET() {
  const { isAdmin } = await getCaller();
  return NextResponse.json({ isAdmin }, { headers: { "Cache-Control": "private, no-store" } });
}
