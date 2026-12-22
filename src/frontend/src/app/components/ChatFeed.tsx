"use client";
import { useEffect, useRef } from "react";
import { CircleAlert } from "lucide-react";
import { useAuth } from "./auth/AuthProvider";
import { MessageBubble } from "./MessageBubble";
import type { Message } from "../types";
import { limitMessage, type ChatError } from "@/lib/usage";
import { scrollActionFor, type FeedSnapshot } from "@/lib/chatScroll";

interface Props {
    messages: Message[];
    isLoading: boolean;
    error: ChatError | null;
}

function Thinking() {
    return (
        <p role="status" className="flex items-center gap-2 font-serif text-[17px] italic text-ink-soft">
            Searching the sources
            <span aria-hidden="true" className="inline-flex gap-1">
                {[0, 1, 2].map((i) => (
                    <span key={i} className="ink-dot h-1.5 w-1.5 rounded-full bg-ink-soft" style={{ animationDelay: `${i * 0.18}s` }} />
                ))}
            </span>
        </p>
    );
}

function ErrorNote({ error }: { error: ChatError }) {
    const { openSignIn } = useAuth();
    return (
        <div role="alert" className="flex gap-3 rounded-r-md border border-l-4 border-rule border-l-error bg-leaf px-4 py-3.5 text-[15.5px] text-ink">
            <CircleAlert size={18} className="mt-0.5 shrink-0 text-error" aria-hidden="true" />
            {error.code === "GUEST_LIMIT_REACHED" ? (
                <div className="flex flex-col items-start gap-3">
                    <p>{limitMessage(error)}</p>
                    <button
                        type="button"
                        onClick={() => openSignIn("guest_limit")}
                        className="min-h-11 rounded-md bg-blue px-4 text-[15px] font-semibold text-paper hover:opacity-90 sm:min-h-9"
                    >
                        Sign in to continue
                    </button>
                </div>
            ) : error.code === "USER_LIMIT_REACHED" ? (
                <p>{limitMessage(error)}</p>
            ) : (
                <p>{error.message}</p>
            )}
        </div>
    );
}

export function ChatFeed({ messages, isLoading, error }: Props) {
    const feedRef = useRef<HTMLDivElement>(null);
    const anchorRef = useRef<HTMLDivElement>(null);
    const prevRef = useRef<FeedSnapshot>({ count: 0, lastRole: null, hasError: false });
    // Set when you scroll up yourself while waiting; cleared when you ask again.
    const userScrolledUpRef = useRef(false);

    // Notice manual scrolling (wheel, touch, keys) on the page's scroll area.
    useEffect(() => {
        const scroller = feedRef.current?.closest<HTMLElement>("[data-chat-scroll]");
        if (!scroller) return;
        const nearBottom = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
        const onWheel = (e: WheelEvent) => {
            if (e.deltaY < 0) userScrolledUpRef.current = true;
            else if (nearBottom()) userScrolledUpRef.current = false;
        };
        const onTouchMove = () => {
            userScrolledUpRef.current = !nearBottom();
        };
        const onKeyDown = (e: KeyboardEvent) => {
            if (["PageUp", "ArrowUp", "Home"].includes(e.key)) userScrolledUpRef.current = true;
        };
        scroller.addEventListener("wheel", onWheel, { passive: true });
        scroller.addEventListener("touchmove", onTouchMove, { passive: true });
        scroller.addEventListener("keydown", onKeyDown);
        return () => {
            scroller.removeEventListener("wheel", onWheel);
            scroller.removeEventListener("touchmove", onTouchMove);
            scroller.removeEventListener("keydown", onKeyDown);
        };
    }, []);

    useEffect(() => {
        const next: FeedSnapshot = {
            count: messages.length,
            lastRole: messages.at(-1)?.role ?? null,
            hasError: Boolean(error),
        };
        if (next.lastRole === "user" && next.count === prevRef.current.count + 1) {
            userScrolledUpRef.current = false;
        }
        const action = scrollActionFor(prevRef.current, next, userScrolledUpRef.current);
        prevRef.current = next;

        if (action === "bottom") {
            anchorRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
        } else if (action === "bottom-instant") {
            anchorRef.current?.scrollIntoView({ behavior: "instant", block: "end" });
        } else if (action === "message-start") {
            // The question the answer belongs to, so its heading stays in view.
            const start = next.lastRole === "assistant" && messages.at(-2)?.role === "user" ? next.count - 2 : next.count - 1;
            feedRef.current
                ?.querySelector(`[data-message-index="${start}"]`)
                ?.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    }, [messages, error]);

    // "Searching the sources" appears just after your question; keep it in view.
    useEffect(() => {
        if (isLoading && !userScrolledUpRef.current) {
            anchorRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
        }
    }, [isLoading]);

    return (
        <div ref={feedRef} className="mx-auto flex w-full max-w-[700px] flex-col px-5 pb-10 pt-7 sm:px-10 sm:pt-10">
            {messages.map((msg, i) => (
                // Each question after the first starts a new section, under a rule.
                <div
                    key={i}
                    data-message-index={i}
                    className={`scroll-mt-6 ${msg.role === "user" ? (i > 0 ? "mt-10 border-t border-rule pt-9" : "") : "mt-5"}`}
                >
                    <MessageBubble message={msg} index={i} />
                </div>
            ))}

            {/* Only until the answer starts streaming in. */}
            {isLoading && messages.at(-1)?.role !== "assistant" && (
                <div className="mt-5">
                    <Thinking />
                </div>
            )}

            {error && (
                <div className="mt-6">
                    <ErrorNote error={error} />
                </div>
            )}

            <div ref={anchorRef} />
        </div>
    );
}
