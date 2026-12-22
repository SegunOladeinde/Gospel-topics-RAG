"use client";
import { useState, type Ref } from "react";
import { ChevronsLeft, Plus, Trash2, X } from "lucide-react";
import { ThemeToggle } from "./ThemeToggle";
import { APP_NAME, TAGLINE } from "@/lib/brand";
import type { ConversationSummary } from "../types";

interface Props {
    // Below 1024px the sidebar is a drawer (see .app-drawer in globals.css):
    // open shows it. From 1024px it's a column, and collapsed hides it.
    open: boolean;
    collapsed: boolean;
    onClose: () => void;
    onCollapse: () => void;
    onNewChat: () => void;
    conversations: ConversationSummary[];
    activeConversationId: string | null;
    onSelectConversation: (id: string) => void;
    onDeleteConversation: (id: string) => Promise<boolean>;
    // While an answer is on its way, chats can't be deleted.
    isBusy: boolean;
    isSignedIn: boolean;
    firstFocusRef?: Ref<HTMLButtonElement>;
}

export const DRAWER_ID = "chat-drawer";

export function Sidebar({
    open, collapsed, onClose, onCollapse, onNewChat,
    conversations, activeConversationId, onSelectConversation, onDeleteConversation,
    isBusy, isSignedIn, firstFocusRef,
}: Props) {
    // The chat showing the "Delete this chat?" confirm step, if any.
    const [confirmingId, setConfirmingId] = useState<string | null>(null);
    const [failedId, setFailedId] = useState<string | null>(null);
    const [deletingId, setDeletingId] = useState<string | null>(null);

    const confirmDelete = async (id: string) => {
        setDeletingId(id);
        const ok = await onDeleteConversation(id);
        setDeletingId(null);
        setConfirmingId(null);
        setFailedId(ok ? null : id);
    };

    return (
        <>
            <aside
                id={DRAWER_ID}
                aria-label="Chats"
                data-open={open}
                data-collapsed={collapsed}
                className="app-drawer flex shrink-0 flex-col border-r border-rule bg-leaf"
            >
                <div className="flex items-start gap-2 px-5 pt-5">
                    <div className="min-w-0 flex-1">
                        <p className="font-serif text-[19px] font-[650] leading-tight text-ink">{APP_NAME}</p>
                        <p className="mt-1 text-[13px] leading-snug text-ink-soft">{TAGLINE}</p>
                    </div>
                    <button
                        type="button"
                        onClick={onClose}
                        aria-label="Close chats"
                        className="app-close-button -mr-2 h-11 w-11 shrink-0 items-center justify-center rounded-md text-ink-soft hover:bg-paper-deep hover:text-ink"
                    >
                        <X size={18} aria-hidden="true" />
                    </button>
                    <button
                        type="button"
                        onClick={onCollapse}
                        aria-label="Hide chats"
                        title="Hide chats"
                        className="app-collapse-button -mr-2 h-9 w-9 shrink-0 items-center justify-center rounded-md text-ink-soft hover:bg-paper-deep hover:text-ink"
                    >
                        <ChevronsLeft size={18} aria-hidden="true" />
                    </button>
                </div>

                <div className="px-4 pb-4 pt-5">
                    <button
                        ref={firstFocusRef}
                        type="button"
                        onClick={onNewChat}
                        className="flex min-h-11 w-full items-center gap-2 rounded-md border border-rule bg-paper px-3 text-[15px] font-semibold text-ink hover:bg-paper-deep"
                    >
                        <Plus size={17} aria-hidden="true" />
                        New question
                    </button>
                </div>

                <nav aria-label="Your chats" className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
                    <h2 className="mb-1.5 px-2 font-serif text-sm italic text-ink-soft">Your chats</h2>
                    {conversations.length > 0 ? (
                        <ul className="space-y-0.5">
                            {conversations.map((conversation) => {
                                const isActive = conversation.id === activeConversationId;
                                if (confirmingId === conversation.id) {
                                    const isDeleting = deletingId === conversation.id;
                                    return (
                                        <li key={conversation.id} className="rounded-md border border-rule bg-paper px-3 py-2.5 text-sm">
                                            <p className="text-ink">Delete this chat? This can&apos;t be undone.</p>
                                            <div className="mt-2 flex gap-2">
                                                <button
                                                    type="button"
                                                    onClick={() => confirmDelete(conversation.id)}
                                                    disabled={isDeleting}
                                                    className="min-h-11 rounded-md bg-error px-3 text-sm font-semibold text-paper disabled:opacity-60 sm:min-h-8"
                                                >
                                                    {isDeleting ? "Deleting…" : "Delete"}
                                                </button>
                                                <button
                                                    type="button"
                                                    onClick={() => setConfirmingId(null)}
                                                    disabled={isDeleting}
                                                    className="min-h-11 rounded-md px-3 text-sm font-semibold text-ink-soft hover:bg-paper-deep sm:min-h-8"
                                                >
                                                    Cancel
                                                </button>
                                            </div>
                                        </li>
                                    );
                                }
                                return (
                                    <li key={conversation.id} className="group relative">
                                        <button
                                            type="button"
                                            onClick={() => onSelectConversation(conversation.id)}
                                            aria-current={isActive ? "page" : undefined}
                                            title={conversation.title}
                                            className={`w-full rounded-md py-2.5 pl-3 pr-11 text-left text-[15px] leading-snug
                                                ${isActive ? "bg-paper-deep text-ink shadow-[inset_2px_0_0_var(--gilt)]" : "text-ink hover:bg-paper-deep"}`}
                                        >
                                            <span className="block truncate">{conversation.title}</span>
                                            {failedId === conversation.id && (
                                                <span className="block text-[13px] text-error">Couldn&apos;t delete. Try again.</span>
                                            )}
                                        </button>
                                        <button
                                            type="button"
                                            onClick={() => {
                                                setFailedId(null);
                                                setConfirmingId(conversation.id);
                                            }}
                                            disabled={isBusy}
                                            aria-label={`Delete chat: ${conversation.title}`}
                                            title="Delete chat"
                                            className="absolute right-0.5 top-1/2 flex h-11 w-11 -translate-y-1/2 items-center justify-center rounded-md text-ink-soft
                                                hover:text-error focus-visible:opacity-100 disabled:cursor-not-allowed disabled:opacity-0
                                                [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100"
                                        >
                                            <Trash2 size={15} aria-hidden="true" />
                                        </button>
                                    </li>
                                );
                            })}
                        </ul>
                    ) : (
                        <p className="px-2 text-sm text-ink-soft">No chats yet.</p>
                    )}
                    {!isSignedIn && (
                        <p className="mt-3 px-2 text-sm leading-snug text-ink-soft">
                            Sign in to keep your chats and get 7 AI answers a day.
                        </p>
                    )}
                </nav>

                <div className="border-t border-rule px-3 py-2">
                    <ThemeToggle />
                </div>
            </aside>
            {/* Dims the page behind the open drawer; hidden from 1024px (globals.css). */}
            <div aria-hidden="true" onClick={onClose} className="app-scrim fixed inset-0 z-30 bg-scrim" />
        </>
    );
}
