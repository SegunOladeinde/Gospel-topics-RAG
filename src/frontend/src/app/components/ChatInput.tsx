"use client";
import { ArrowUp, Square } from "lucide-react";
import { useLayoutEffect, useRef, useSyncExternalStore, type FormEvent, type KeyboardEvent } from "react";
import { MAX_QUESTION_CHARS, TOUCH_QUERY, counterText, enterKeyHintFor, isSendKey } from "@/lib/chatInput";
import { SiteFooter } from "./SiteFooter";

// The box grows with the text up to this many lines, then scrolls.
const MAX_LINES = 6;
const LINE_HEIGHT_PX = 26;
const VERTICAL_PADDING_PX = 16; // py-2 on the textarea; scrollHeight includes it

// Whether this is a touch device, kept current if that changes (a tablet's
// keyboard attached). The server renders the computer version.
function subscribeToTouch(onChange: () => void) {
    const query = window.matchMedia(TOUCH_QUERY);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
}

function useIsTouch(): boolean {
    return useSyncExternalStore(subscribeToTouch, () => window.matchMedia(TOUCH_QUERY).matches, () => false);
}

interface Props {
    value: string;
    onChange: (val: string) => void;
    onSubmit: (question: string) => void;
    isLoading: boolean;
    // Remaining-questions text under the box; null shows nothing.
    usageText?: string | null;
    // While an answer is on its way, Send becomes Stop.
    onStop?: () => void;
    canStop?: boolean;
}

// The question box, pinned to the bottom of the chat column (the answers
// scroll above it), with the usage line and the footer under it.
export function ChatInput({ value, onChange, onSubmit, isLoading, usageText, onStop, canStop = false }: Props) {
    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const touch = useIsTouch();
    const counter = counterText(value.length);

    // Auto-grow: measure the content, then cap at MAX_LINES (scroll beyond).
    useLayoutEffect(() => {
        const textarea = textareaRef.current;
        if (!textarea) return;
        textarea.style.height = "auto";
        const maxHeight = MAX_LINES * LINE_HEIGHT_PX + VERTICAL_PADDING_PX;
        textarea.style.height = `${Math.min(textarea.scrollHeight, maxHeight)}px`;
        textarea.style.overflowY = textarea.scrollHeight > maxHeight ? "auto" : "hidden";
    }, [value]);

    const submit = () => {
        const trimmed = value.trim();
        if (trimmed && !isLoading) onSubmit(trimmed);
    };

    const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
        e.preventDefault();
        submit();
    };

    const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
        if (isSendKey({ key: e.key, shiftKey: e.shiftKey, isComposing: e.nativeEvent.isComposing, keyCode: e.keyCode, touch })) {
            e.preventDefault();
            submit();
        }
    };

    return (
        <div className="shrink-0 border-t border-rule bg-paper px-3 pb-[max(8px,env(safe-area-inset-bottom))] pt-3 sm:px-6 lg:border-t-0 lg:px-10 lg:pb-3">
            <div className="mx-auto w-full max-w-[700px]">
                <form
                    onSubmit={handleSubmit}
                    className="flex items-end gap-2 rounded-lg border border-ink-soft bg-leaf py-1.5 pl-4 pr-1.5 focus-within:border-blue focus-within:ring-1 focus-within:ring-blue"
                >
                    {/* 17px text: anything under 16px makes iOS Safari zoom in on focus. */}
                    <textarea
                        ref={textareaRef}
                        rows={1}
                        value={value}
                        // maxLength stops typing/pasting; the slice also covers autofill and scripts.
                        onChange={(e) => onChange(e.target.value.slice(0, MAX_QUESTION_CHARS))}
                        onKeyDown={handleKeyDown}
                        placeholder="Ask a gospel question"
                        disabled={isLoading}
                        maxLength={MAX_QUESTION_CHARS}
                        aria-label="Your question"
                        enterKeyHint={enterKeyHintFor(touch)}
                        style={{ lineHeight: `${LINE_HEIGHT_PX}px` }}
                        className="min-w-0 flex-1 resize-none bg-transparent py-2 font-serif text-[17px] text-ink outline-none
                          placeholder:italic placeholder:text-ink-soft disabled:opacity-60"
                    />
                    {canStop && onStop ? (
                        <button
                            type="button"
                            onClick={onStop}
                            aria-label="Stop generating"
                            title="Stop"
                            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md bg-ink text-paper hover:opacity-90"
                        >
                            <Square size={13} fill="currentColor" aria-hidden="true" />
                        </button>
                    ) : (
                        <button
                            type="submit"
                            disabled={isLoading || !value.trim()}
                            aria-label="Send message"
                            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md bg-blue text-paper hover:opacity-90
                              disabled:cursor-not-allowed disabled:opacity-45"
                        >
                            <ArrowUp size={19} strokeWidth={2.2} aria-hidden="true" />
                        </button>
                    )}
                </form>
                <div className="mt-1.5 flex items-center justify-between gap-3 px-1 text-[13px] text-ink-soft">
                    <p aria-live="polite" className="min-w-0 flex-1">
                        {usageText}
                    </p>
                    {counter && (
                        <p aria-live="polite" className={`shrink-0 tabular-nums ${value.length >= MAX_QUESTION_CHARS ? "font-semibold text-gilt-text" : ""}`}>
                            {counter}
                        </p>
                    )}
                </div>
                <SiteFooter className="px-1" />
            </div>
        </div>
    );
}
