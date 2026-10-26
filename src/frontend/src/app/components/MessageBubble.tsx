"use client";
import { Info, Search, ShieldCheck } from "lucide-react";
import ReactMarkdown from "react-markdown";
import type { Message, SourceLink } from "../types";
import { NOT_VERIFIED_NOTE, searchNoticeMessage, type PassageCard } from "@/lib/usage";
import { CopyButton } from "./CopyButton";

interface Props {
    message: Message;
}

const CHIP_CLASS =
    "rounded-lg border border-[#7c6cfc]/30 bg-[#7c6cfc]/10 backdrop-blur-md px-3 py-1 text-xs font-medium text-[#7c6cfc] dark:text-[#a599ff] dark:border-[#7c6cfc]/40 dark:bg-[#7c6cfc]/20";

// Passage search mode: why there's no AI answer, then the passages as cards.
function PassageSearch({ message }: Props) {
    const passages: PassageCard[] = message.passages ?? [];
    return (
        <div className="relative z-10">
            <p className="flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-sm text-amber-900 dark:text-amber-200">
                <Search size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
                <span>{searchNoticeMessage(message.notice)}</span>
            </p>
            {passages.length === 0 ? (
                <p className="mt-3 text-sm text-slate-600 dark:text-neutral-400">No passages matched this question.</p>
            ) : (
                <ol className="mt-3 space-y-2">
                    {passages.map((passage) => (
                        <li
                            key={passage.id}
                            className="rounded-xl border border-white/70 bg-white/50 px-4 py-3 dark:border-white/[0.06] dark:bg-white/[0.03]"
                        >
                            <div className="text-xs font-medium text-[#7c6cfc] dark:text-[#a599ff]">{passage.label}</div>
                            <div className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-white">
                                {passage.url ? (
                                    <a href={passage.url} target="_blank" rel="noopener noreferrer" className="hover:underline">
                                        {passage.title}
                                    </a>
                                ) : (
                                    passage.title
                                )}
                            </div>
                            <p className="mt-1 text-sm leading-relaxed text-slate-700 dark:text-neutral-300">{passage.excerpt}</p>
                            {passage.url && (
                                <a
                                    href={passage.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="mt-1 inline-block text-xs text-[#7c6cfc] underline dark:text-[#9b8dff]"
                                >
                                    Read it on churchofjesuschrist.org
                                </a>
                            )}
                        </li>
                    ))}
                </ol>
            )}
        </div>
    );
}

export function MessageBubble({ message }: Props) {
    const isUser = message.role === "user";
    // A backend without source_links yet: show the bare ids as plain text
    // rather than linking them, since relative links 404.
    const sourceLinks: SourceLink[] =
        message.sourceLinks ??
        (message.sources ?? []).map((id) => ({ id, label: id, url: null }));

    return (
        <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
            <div
                className={`relative max-w-[92%] sm:max-w-[82%] rounded-2xl px-5 py-4 ${isUser
                    ? // User bubble
                    "rounded-br-sm bg-gradient-to-br from-[#8d7cff] to-[#6b58ff] text-white shadow-md shadow-[#7c6cfc]/20 ring-1 ring-inset ring-white/20"
                    : // Assistant card
                    "rounded-bl-sm border" +
                    /* Light: Heavy glass */
                    " border-white/80 bg-white/40 backdrop-blur-xl shadow-[0_8px_30px_rgb(0,0,0,0.06)] text-slate-800" +
                    /* Dark: Smoked glass */
                    " dark:border-white/[0.05] dark:bg-white/[0.02] dark:backdrop-blur-2xl dark:text-neutral-100"
                    }`}
            >
                {isUser ? (
                    <p className="whitespace-pre-wrap text-[15px] leading-relaxed relative z-10">
                        {message.content}
                    </p>
                ) : message.kind === "search" ? (
                    <PassageSearch message={message} />
                ) : (
                    <div
                        className="
              relative z-10 max-w-none text-[15px] leading-relaxed break-words
              [&_p]:my-2 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0
              [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5
              [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5
              [&_li]:my-0.5
              [&_h1]:my-2 [&_h1]:text-base [&_h1]:font-semibold text-slate-900 dark:text-white
              [&_h2]:my-2 [&_h2]:text-base [&_h2]:font-semibold text-slate-900 dark:text-white
              [&_h3]:my-1.5 [&_h3]:text-sm [&_h3]:font-semibold text-slate-900 dark:text-white
              [&_strong]:font-semibold [&_strong]:text-slate-900 dark:[&_strong]:text-white
              [&_a]:text-[#7c6cfc] [&_a]:underline dark:[&_a]:text-[#9b8dff]
              [&_code]:rounded-md [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:text-[13px]
              [&_code]:bg-white/50 [&_code]:text-slate-800
              dark:[&_code]:bg-white/[0.05] dark:[&_code]:text-neutral-300 dark:[&_code]:border dark:[&_code]:border-white/10
              [&_blockquote]:my-3 [&_blockquote]:border-l-[3px] [&_blockquote]:pl-4
              [&_blockquote]:border-slate-400/50 [&_blockquote]:text-slate-600
              dark:[&_blockquote]:border-[#7c6cfc]/50 dark:[&_blockquote]:text-neutral-300 dark:[&_blockquote]:bg-white/[0.02] dark:[&_blockquote]:py-1 dark:[&_blockquote]:pr-2 dark:[&_blockquote]:rounded-r-md
            "
                    >
                        <ReactMarkdown>
                            {message.content || (message.stopped ? "_Stopped before an answer arrived._" : "")}
                        </ReactMarkdown>
                    </div>
                )}

                {/* Source pills — assistant only */}
                {!isUser && sourceLinks.length > 0 && (
                    <div className="relative z-10 mt-4 flex flex-wrap gap-2 border-t pt-4 border-white/60 dark:border-white/[0.05]">
                        {sourceLinks.map((link, i) =>
                            link.url ? (
                                <a
                                    key={i}
                                    href={link.url}
                                    title={link.id}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className={`${CHIP_CLASS} hover:opacity-80 transition-opacity`}
                                >
                                    {link.label}
                                </a>
                            ) : (
                                <span key={i} title={link.id} className={CHIP_CLASS}>
                                    {link.label}
                                </span>
                            )
                        )}
                    </div>
                )}

                {!isUser && message.kind !== "search" && (
                    <div className="relative z-10 mt-3 -mb-1.5 -mr-2 flex items-center justify-end gap-2">
                        {message.verified && !message.streaming && (
                            <span
                                className="mr-auto inline-flex items-center gap-1 text-xs text-emerald-600 dark:text-emerald-400"
                                title="Every statement in this answer was checked against the sources shown."
                            >
                                <ShieldCheck size={13} aria-hidden="true" />
                                Verified against sources
                            </span>
                        )}
                        {message.checkFailed && !message.verified && !message.streaming && (
                            <span
                                className="mr-auto inline-flex items-center gap-1 text-xs text-amber-700 dark:text-amber-300"
                                title="The automatic check of this answer against its sources couldn't run."
                            >
                                <Info size={13} aria-hidden="true" />
                                {NOT_VERIFIED_NOTE}
                            </span>
                        )}
                        {message.stopped && message.content && (
                            <span className="text-xs text-slate-500 dark:text-neutral-500">Stopped</span>
                        )}
                        <CopyButton text={message.content} disabled={message.streaming || !message.content} />
                    </div>
                )}
            </div>
        </div>
    );
}
