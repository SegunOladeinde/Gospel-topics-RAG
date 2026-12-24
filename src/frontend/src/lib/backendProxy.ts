import { NextResponse } from "next/server";

import { buildBackendHeaders } from "./admin";
import { backendEndpoint } from "./backendUrl";

// Server-only: imported by the API routes, which run on the Next.js server,
// so BACKEND_URL and BACKEND_API_KEY are safe to read here. Neither must be
// prefixed with NEXT_PUBLIC_, which would bundle it into client-side JS.
// No hardcoded fallback for BACKEND_URL on purpose -- an unconfigured
// deployment should fail loudly instead of silently talking to localhost.
// BACKEND_URL is the full query endpoint, e.g.
// https://gospel-topics-rag.onrender.com/api/v1/query
const BACKEND_URL = process.env.BACKEND_URL;
const BACKEND_API_KEY = process.env.BACKEND_API_KEY;

// A sleeping Render instance takes up to about a minute to boot and load the
// indexes, so give the backend 55s. That stays under the routes' 60s
// maxDuration, so we still get to send the friendly message before Vercel
// kills the function.
const BACKEND_TIMEOUT_MS = 55_000;

// The query routes allow QUERY_MAX_DURATION_S (Vercel's limit for the plan),
// so they can wait out a whole cold start instead of asking the user to
// retry. Their wait for the backend's first byte stays well under it.
export const QUERY_BACKEND_TIMEOUT_MS = 150_000;

export const WAKING_UP_MESSAGE =
  "Waking up the server, please try again in a moment.";

interface ProxyOptions {
  // Relative to BACKEND_URL; null means BACKEND_URL itself (the query endpoint).
  path: string | string[] | null;
  method: "GET" | "POST" | "DELETE";
  body?: unknown;
  userId: string | null;
  isAdmin: boolean;
  // Fingerprint of the verified email, for moving an old account's chats over.
  emailSha256?: string | null;
  // Pass a text/event-stream answer straight through instead of reading JSON.
  stream?: boolean;
  // The browser's request signal: if the user stops or leaves, the backend
  // request is cancelled too (so a streaming answer stops being generated).
  signal?: AbortSignal;
  // How long to wait for the backend to answer (default BACKEND_TIMEOUT_MS).
  timeoutMs?: number;
}

// Forwards one request to the FastAPI backend with the shared API key and
// the caller's identity attached server-side (see buildBackendHeaders: the
// browser can't set them), and turns cold starts and Render's HTML error
// pages into a JSON { detail } the UI can show.
export async function proxyToBackend(
  incoming: Headers,
  { path, method, body, userId, isAdmin, emailSha256 = null, stream = false, signal, timeoutMs = BACKEND_TIMEOUT_MS }: ProxyOptions
): Promise<NextResponse> {
  const missing = [
    !BACKEND_URL && "BACKEND_URL",
    !BACKEND_API_KEY && "BACKEND_API_KEY",
  ].filter(Boolean);
  if (!BACKEND_URL || !BACKEND_API_KEY) {
    console.error(`Missing environment variable(s): ${missing.join(", ")}`);
    return NextResponse.json(
      {
        detail: `Server misconfiguration: ${missing.join(" and ")} ${
          missing.length > 1 ? "are" : "is"
        } not set.`,
      },
      { status: 500 }
    );
  }

  // The timeout covers waiting for the backend (a cold start). Once a
  // stream has started it's cleared, so a long answer isn't cut off.
  const controller = new AbortController();
  const timer = setTimeout(
    () => controller.abort(new DOMException("Backend timed out", "TimeoutError")),
    timeoutMs
  );
  signal?.addEventListener("abort", () => controller.abort(signal.reason), { once: true });

  let backendResponse: Response;
  try {
    backendResponse = await fetch(
      path === null ? BACKEND_URL : backendEndpoint(BACKEND_URL, path),
      {
        method,
        headers: buildBackendHeaders(incoming, {
          apiKey: BACKEND_API_KEY,
          userId,
          isAdmin,
          emailSha256,
          mirrorSecret: process.env.MIRROR_SHARED_SECRET,
        }),
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
        cache: "no-store",
      }
    );
  } catch (err) {
    clearTimeout(timer);
    // Timeout: almost always a cold start that's still booting.
    // Other network errors: the instance is down, restarting or deploying.
    const timedOut = err instanceof Error && err.name === "TimeoutError";
    console.error(
      timedOut
        ? `Backend did not respond within ${timeoutMs / 1000}s`
        : "Failed to reach the backend service",
      err
    );
    return NextResponse.json(
      { detail: WAKING_UP_MESSAGE },
      { status: timedOut ? 504 : 503 }
    );
  }

  if (backendResponse.status === 204) {
    clearTimeout(timer);
    return new NextResponse(null, { status: 204 });
  }

  const isEventStream = (backendResponse.headers.get("content-type") ?? "").startsWith(
    "text/event-stream"
  );
  if (stream && backendResponse.ok && isEventStream && backendResponse.body) {
    clearTimeout(timer);
    return new NextResponse(backendResponse.body, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
      },
    });
  }

  // Refusals (429, 400, ...) arrive as JSON even on the streaming endpoint.
  const data = await backendResponse.json().catch(() => null);
  clearTimeout(timer);
  if (data === null) {
    // Render answers 502/503/504 with an HTML page while an instance is
    // waking up or redeploying, so there's no JSON detail to pass through.
    const waking = [502, 503, 504].includes(backendResponse.status);
    return NextResponse.json(
      {
        detail: waking
          ? WAKING_UP_MESSAGE
          : `Unexpected response from the backend (${backendResponse.status}).`,
      },
      { status: backendResponse.ok ? 502 : backendResponse.status }
    );
  }
  return NextResponse.json(data, {
    status: backendResponse.status,
    headers: { "Cache-Control": "private, no-store" },
  });
}
