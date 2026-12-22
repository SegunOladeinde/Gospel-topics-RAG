"use client";
import { useMemo, type MouseEvent } from "react";
import { Check, Info } from "lucide-react";
import ReactMarkdown, { type Components } from "react-markdown";
import type { Message, SourceLink } from "../types";
import { NOT_VERIFIED_NOTE, searchNoticeMessage, type PassageCard } from "@/lib/usage";
import { annotate, type Footnote } from "@/lib/footnotes";
import { useAuth } from "./auth/AuthProvider";
import { CopyButton } from "./CopyButton";

interface Props {
    message: Message;
    // Its place in the chat, so footnote ids are unique on the page.
    index: number;
}

const footnoteId = (index: number, letter: string) => `fn-${index}-${letter}`;

const prefersReducedMotion = () =>
    typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Scrolls to a footnote and moves focus there (which also marks it briefly).
function jumpTo(event: MouseEvent<HTMLAnchorElement>, id: string) {
    const target = document.getElementById(id);
    if (!target) return;
    event.preventDefault();
    target.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "center" });
    target.focus({ preventScroll: true });
}

function GospelLibraryLink({ url }: { url: string | null }) {
    if (!url) return <span className="text-sm text-ink-soft">No link available for this source</span>;
    return (
        <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-11 items-center gap-1 font-sans text-[15px] font-semibold text-blue underline decoration-1 underline-offset-[3px] hover:decoration-2 sm:min-h-0"
        >
            Open in Gospel Library <span aria-hidden="true">↗</span>
            <span className="sr-only"> (opens in a new tab)</span>
        </a>
    );
}

// The sources under an answer, lettered to match the answer's footnotes.
function Footnotes({ footnotes, index }: { footnotes: Footnote[]; index: number }) {
    return (
        <div className="mt-7">
            <hr aria-hidden="true" className="mb-4 h-0.5 w-14 border-0 bg-gilt" />
            <ol aria-label="Sources" className="space-y-1">
                {footnotes.map((note) => (
                    <li
                        key={note.letter}
                        id={footnoteId(index, note.letter)}
                        tabIndex={-1}
                        className="footnote -mx-2 grid scroll-mt-24 grid-cols-[30px_1fr] rounded-md px-2 py-2"
                    >
                        <span aria-hidden="true" className="font-serif text-[19px] font-bold italic leading-6 text-blue">
                            {note.letter}
                        </span>
                        <div className="font-serif text-[16px] leading-6">
                            <span className="sr-only">Footnote {note.letter}: </span>
                            <span className="font-[650] text-ink">{note.title}</span>
                            {note.collection && <span className="text-ink-soft">. {note.collection}</span>}
                            <div className="mt-0.5">
                                <GospelLibraryLink url={note.url} />
                            </div>
                        </div>
                    </li>
                ))}
            </ol>
        </div>
    );
}

// Passage search mode: why there's no AI answer (a ribbon bookmark), then the passages.
function PassageSearch({ message }: { message: Message }) {
    const { openSignIn } = useAuth();
    const passages: PassageCard[] = message.passages ?? [];
    return (
        <div>
            <div
                role="status"
                className="mb-7 flex flex-wrap items-center justify-between gap-3 rounded-r-md border border-l-4 border-rule border-l-gilt bg-leaf px-4 py-3.5"
            >
                <p className="max-w-[46ch] font-serif text-[16.5px] italic leading-normal text-ink">{searchNoticeMessage(message.notice)}</p>
                {message.notice?.reason === "guest_limit" && (
                    <button
                        type="button"
                        onClick={() => openSignIn("guest_limit")}
                        className="min-h-11 rounded-md bg-blue px-4 text-[15px] font-semibold text-paper hover:opacity-90 sm:min-h-9"
                    >
                        Sign in
                    </button>
                )}
            </div>
            {passages.length === 0 ? (
                <p className="font-serif text-[17px] text-ink-soft">No passages matched this question. Try asking it another way.</p>
            ) : (
                <ol aria-label="Passages">
                    {passages.map((passage) => (
                        <li key={passage.id} className="border-t border-rule pb-5 pt-4">
                            <p className="font-serif text-[15px] italic text-ink-soft">{passage.label}</p>
                            <h3 className="mt-0.5 font-serif text-[18px] font-[650] leading-snug text-ink">{passage.title}</h3>
                            <p className="mt-1.5 font-serif text-[17px] leading-[1.65] text-ink">{passage.excerpt}</p>
                            <div className="mt-1.5">
                                <GospelLibraryLink url={passage.url} />
                            </div>
                        </li>
                    ))}
                </ol>
            )}
        </div>
    );
}

// The answer's text, styled like a page of scripture, with footnote letters.
function AnswerText({ markdown, footnotes, index }: { markdown: string; footnotes: Footnote[]; index: number }) {
    const components: Components = useMemo(
        () => ({
            a: ({ href, children }) => {
                const letter = href?.startsWith("#fn-") ? href.slice(4) : null;
                const note = letter ? footnotes.find((f) => f.letter === letter) : undefined;
                if (letter && note) {
                    const id = footnoteId(index, letter);
                    return (
                        <sup className="ml-px mr-0.5 text-[0.8em]">
                            <a
                                href={`#${id}`}
                                onClick={(event) => jumpTo(event, id)}
                                aria-label={`Footnote ${letter}: ${note.title}`}
                                className="footnote-ref font-serif font-bold italic text-blue no-underline hover:underline"
                            >
                                {children}
                            </a>
                        </sup>
                    );
                }
                return (
                    <a href={href} target="_blank" rel="noopener noreferrer" className="text-blue underline underline-offset-[3px]">
                        {children}
                    </a>
                );
            },
        }),
        [footnotes, index],
    );
    return (
        <div
            className="break-words font-serif text-[17.5px] leading-[1.72] text-ink sm:text-[18.5px]
              [&_blockquote]:my-4 [&_blockquote]:border-l-2 [&_blockquote]:border-gilt [&_blockquote]:pl-4 [&_blockquote]:italic
              [&_h1]:mb-2 [&_h1]:mt-5 [&_h1]:text-[1.1em] [&_h1]:font-[650] [&_h2]:mb-2 [&_h2]:mt-5 [&_h2]:text-[1.05em] [&_h2]:font-[650]
              [&_h3]:mb-1.5 [&_h3]:mt-4 [&_h3]:font-[650] [&_li]:my-1 [&_ol]:my-3 [&_ol]:list-decimal [&_ol]:pl-6
              [&_p]:mb-[1em] [&_p:last-child]:mb-0 [&_strong]:font-[650] [&_ul]:my-3 [&_ul]:list-disc [&_ul]:pl-6"
        >
            <ReactMarkdown components={components}>{markdown}</ReactMarkdown>
        </div>
    );
}

export function MessageBubble({ message, index }: Props) {
    // A backend without source_links yet: show the bare ids as plain text
    // rather than linking them, since relative links 404.
    const sourceLinks: SourceLink[] = useMemo(
        () => message.sourceLinks ?? (message.sources ?? []).map((id) => ({ id, label: id, url: null })),
        [message.sourceLinks, message.sources],
    );
    const text = message.content || (message.stopped ? "_Stopped before an answer arrived._" : "");
    const { markdown, footnotes } = useMemo(() => annotate(text, sourceLinks), [text, sourceLinks]);

    if (message.role === "user") {
        const long = message.content.length > 140;
        return (
            <h2
                className={`whitespace-pre-wrap text-balance font-serif font-[650] leading-tight tracking-[-0.01em] text-ink
                  ${long ? "text-[20px] sm:text-[22px]" : "text-[24px] sm:text-[29px]"}`}
            >
                {message.content}
            </h2>
        );
    }

    if (message.kind === "search") return <PassageSearch message={message} />;

    return (
        <article aria-label="Answer">
            <AnswerText markdown={markdown} footnotes={footnotes} index={index} />
            {footnotes.length > 0 && <Footnotes footnotes={footnotes} index={index} />}
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-ink-soft">
                {message.verified && !message.streaming && (
                    <span className="inline-flex items-center gap-1.5" title="Every statement in this answer was checked against the sources shown.">
                        <Check size={16} className="text-blue" aria-hidden="true" />
                        Checked against these sources
                    </span>
                )}
                {message.checkFailed && !message.verified && !message.streaming && (
                    <span
                        className="inline-flex items-center gap-1.5 font-semibold text-gilt-text"
                        title="The automatic check of this answer against its sources couldn't run."
                    >
                        <Info size={16} aria-hidden="true" />
                        {NOT_VERIFIED_NOTE}
                    </span>
                )}
                {message.stopped && message.content && <span className="italic">Stopped</span>}
                <CopyButton text={message.content} disabled={message.streaming || !message.content} />
            </div>
        </article>
    );
}
