import { NextRequest } from "next/server";

import { proxyToBackend } from "@/lib/backendProxy";
import { getCaller } from "@/lib/currentCaller";

export const maxDuration = 60;

// How many questions the caller has left, for the remaining-questions
// indicator. Guests are counted by IP, so the client IP is forwarded too.
export async function GET(request: NextRequest) {
  const { userId, isAdmin, emailSha256 } = await getCaller();
  return proxyToBackend(request.headers, {
    path: "usage",
    method: "GET",
    userId,
    isAdmin,
    emailSha256,
  });
}
