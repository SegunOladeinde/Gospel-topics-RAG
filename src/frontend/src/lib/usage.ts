// Question allowance helpers shared by the chat hook and UI. Pure functions
// with no Next.js/React imports so tests/usage.test.mjs can run them with
// plain `node --test`.

// Mirrors Usage in src/backend/usage.py. limit/remaining are null for admins.
export interface Usage {
  is_guest: boolean;
  is_admin: boolean;
  limit: number | null;
  used: number;
  remaining: number | null;
  reset_at: string | null;
}

export type LimitCode = "GUEST_LIMIT_REACHED" | "USER_LIMIT_REACHED";

export interface ChatError {
  message: string;
  code?: LimitCode;
  resetAt?: string | null;
}

export const BURST_LIMIT_MESSAGE = "Slow down a little, please try again in a few seconds.";

// The backend accepts at most this many messages per request.
export const MAX_REQUEST_MESSAGES = 20;

// Keep the newest messages; the backend trims history further for the model.
export function trimForRequest<T>(messages: T[]): T[] {
  return messages.slice(-MAX_REQUEST_MESSAGES);
}

// Turn a failed /api/query response body into something the UI can show.
export function toChatError(status: number, body: unknown): ChatError {
  const data = (body ?? {}) as { detail?: unknown; reset_at?: unknown };
  const detail = typeof data.detail === "string" ? data.detail : undefined;
  if (status === 429 && (detail === "GUEST_LIMIT_REACHED" || detail === "USER_LIMIT_REACHED")) {
    return {
      message: detail,
      code: detail,
      resetAt: typeof data.reset_at === "string" ? data.reset_at : null,
    };
  }
  if (status === 429) {
    // The backend's 10-requests-a-minute burst limit (slowapi), not the
    // daily question limit: it clears on its own within a minute.
    return { message: BURST_LIMIT_MESSAGE };
  }
  return { message: detail ?? `Request failed (${status})` };
}

// "3:42 PM" if it's today where the user is, otherwise "Thu 3:42 PM".
// locale/timeZone are only passed by tests; the browser's own are used otherwise.
export function formatResetTime(
  resetAt: string,
  now: Date = new Date(),
  locale?: string,
  timeZone?: string
): string {
  const reset = new Date(resetAt);
  const day = (date: Date) => date.toLocaleDateString(locale ?? "en-CA", { timeZone });
  const sameDay = day(reset) === day(now);
  return reset.toLocaleString(locale, {
    timeZone,
    hour: "numeric",
    minute: "2-digit",
    ...(sameDay ? {} : { weekday: "short" }),
  });
}

export function limitMessage(error: ChatError, now?: Date, locale?: string, timeZone?: string): string {
  if (error.code === "GUEST_LIMIT_REACHED") {
    return "You've used your free question. Sign in to keep asking: signed-in users get 7 questions a day.";
  }
  if (error.code === "USER_LIMIT_REACHED") {
    return error.resetAt
      ? `You've reached your limit of 7 questions in 24 hours. You can ask again at ${formatResetTime(
          error.resetAt,
          now,
          locale,
          timeZone
        )}.`
      : "You've reached your limit of 7 questions in 24 hours. Please try again later.";
  }
  return error.message;
}

// Text for the remaining-questions indicator, or null to show nothing
// (admins get the "Admin · unlimited" badge instead; no usage = no limits).
export function usageLabel(usage: Usage | null, now?: Date, locale?: string, timeZone?: string): string | null {
  if (!usage || usage.is_admin || usage.limit === null || usage.remaining === null) return null;
  if (usage.is_guest) {
    return usage.remaining > 0
      ? "1 free question · sign in for 7 a day"
      : "Free question used · sign in for 7 a day";
  }
  if (usage.remaining > 0) {
    return `${usage.remaining} of ${usage.limit} questions left`;
  }
  return usage.reset_at
    ? `No questions left · more at ${formatResetTime(usage.reset_at, now, locale, timeZone)}`
    : "No questions left";
}

// Passage search mode: no AI answer (out of answers, or the AI budget is
// used up), just the most relevant passages. Mirrors PassageCard and
// SearchNotice in src/backend/main.py.
export type SearchReason = "guest_limit" | "user_limit" | "daily_budget" | "monthly_budget";

export interface SearchNotice {
  reason: SearchReason;
  resets_at: string | null;
}

export interface PassageCard {
  id: string;
  label: string;
  title: string;
  excerpt: string;
  url: string | null;
}

// Shown under an answer whose claim check couldn't run.
export const NOT_VERIFIED_NOTE = "Not fully verified, please check the sources";

const PASSAGES_FOLLOW = "Meanwhile, here are the most relevant passages for your question.";

// "November 1" in the viewer's time zone.
export function formatResetDate(resetAt: string, locale?: string, timeZone?: string): string {
  return new Date(resetAt).toLocaleDateString(locale, { timeZone, month: "long", day: "numeric" });
}

// The banner above passage search results.
export function searchNoticeMessage(
  notice: SearchNotice | null | undefined,
  now?: Date,
  locale?: string,
  timeZone?: string
): string {
  switch (notice?.reason) {
    case "guest_limit":
      return "Sign in for 7 AI answers a day, or keep searching the sources below.";
    case "user_limit":
      return notice.resets_at
        ? `You've used your 7 AI answers for today (resets at ${formatResetTime(
            notice.resets_at,
            now,
            locale,
            timeZone
          )}). You can still search the sources below.`
        : "You've used your 7 AI answers for today. You can still search the sources below.";
    case "monthly_budget":
      return notice.resets_at
        ? `This free study tool has used its AI budget for this month. AI answers return on ${formatResetDate(
            notice.resets_at,
            locale,
            timeZone
          )}. ${PASSAGES_FOLLOW}`
        : `This free study tool has used its AI budget for this month. ${PASSAGES_FOLLOW}`;
    case "daily_budget":
      return notice.resets_at
        ? `This free study tool has used today's AI budget. AI answers return at ${formatResetTime(
            notice.resets_at,
            now,
            locale,
            timeZone
          )}. ${PASSAGES_FOLLOW}`
        : `This free study tool has used today's AI budget. ${PASSAGES_FOLLOW}`;
    default:
      // A saved search reopened later: the reason isn't kept.
      return "AI answers weren't available for this question. Here are the most relevant passages.";
  }
}
