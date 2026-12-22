import { NextRequest, NextResponse } from "next/server";

import { proxyToBackend, QUERY_BACKEND_TIMEOUT_MS } from "@/lib/backendProxy";
import { getCaller } from "@/lib/currentCaller";

// The most the Hobby plan allows with Fluid compute, as for the streaming
// route: long enough to wait out a Render cold start.
export const maxDuration = 300;

// Proxies the browser's chat request to the FastAPI backend, attaching the
// shared API key and the caller's identity server-side so neither can be
// set or seen by client-side code.
export async function POST(request: NextRequest) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON body." }, { status: 400 });
  }

  const { userId, isAdmin, emailSha256 } = await getCaller();
  return proxyToBackend(request.headers, {
    path: null,
    method: "POST",
    body,
    userId,
    isAdmin,
    emailSha256,
    timeoutMs: QUERY_BACKEND_TIMEOUT_MS,
  });
}
