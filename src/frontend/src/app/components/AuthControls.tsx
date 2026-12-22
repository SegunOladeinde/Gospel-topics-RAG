"use client";
import { LogOut } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { useAuth } from "./auth/AuthProvider";

// Asks the server whether the signed-in user is an admin (ADMIN_EMAILS is
// server-only). Display only: /api/query re-checks on every question.
function AdminBadge({ userId }: { userId: string }) {
    // Remember which user the answer was for, so a stale answer never shows
    // after switching accounts.
    const [adminUserId, setAdminUserId] = useState<string | null>(null);

    useEffect(() => {
        let cancelled = false;
        fetch("/api/me")
            .then((res) => (res.ok ? res.json() : null))
            .then((data: { isAdmin?: boolean } | null) => {
                if (!cancelled) setAdminUserId(data?.isAdmin ? userId : null);
            })
            .catch(() => {});
        return () => {
            cancelled = true;
        };
    }, [userId]);

    if (adminUserId !== userId) return null;
    return (
        <span
            title="Admin: no daily question limit"
            className="whitespace-nowrap rounded border border-gilt px-2 py-0.5 text-[13px] font-semibold text-gilt-text"
        >
            Admin<span className="hidden sm:inline">, no limit</span>
        </span>
    );
}

// The signed-in user's initial; the menu holds their email and Sign out.
function AccountMenu({ email }: { email: string }) {
    const { signOut } = useAuth();
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (!open) return;
        const onPointer = (e: PointerEvent) => {
            if (!ref.current?.contains(e.target as Node)) setOpen(false);
        };
        const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
        document.addEventListener("pointerdown", onPointer);
        document.addEventListener("keydown", onKey);
        return () => {
            document.removeEventListener("pointerdown", onPointer);
            document.removeEventListener("keydown", onKey);
        };
    }, [open]);

    return (
        <div ref={ref} className="relative">
            <button
                type="button"
                onClick={() => setOpen((v) => !v)}
                aria-expanded={open}
                aria-haspopup="true"
                aria-label={`Account: ${email}`}
                className="inline-flex h-11 w-11 items-center justify-center rounded-full sm:h-9 sm:w-9"
            >
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-ink-soft bg-leaf font-serif text-[16px] font-semibold uppercase text-ink">
                    {email.charAt(0) || "?"}
                </span>
            </button>
            {open && (
                <div className="absolute right-0 top-full z-40 mt-2 w-64 rounded-lg border border-rule bg-leaf p-2 text-ink shadow-[0_6px_24px_rgba(35,33,28,0.12)]">
                    <p className="px-3 pb-2 pt-1.5 text-[13px] text-ink-soft">
                        Signed in as
                        <span className="block truncate text-[15px] font-semibold text-ink">{email}</span>
                    </p>
                    <button
                        type="button"
                        onClick={() => {
                            setOpen(false);
                            void signOut();
                        }}
                        className="flex min-h-11 w-full items-center gap-2.5 rounded-md px-3 text-[15px] hover:bg-paper-deep"
                    >
                        <LogOut size={16} aria-hidden="true" />
                        Sign out
                    </button>
                </div>
            )}
        </div>
    );
}

// Sign in, or the account menu (and the admin badge) once signed in.
export function AuthControls() {
    const { user, isLoaded, openSignIn } = useAuth();
    // Nothing until the session is read, so "Sign in" doesn't flash for signed-in users.
    if (!isLoaded) return <div className="h-11 sm:h-9" aria-hidden="true" />;
    return (
        <div className="flex items-center gap-2.5">
            {user ? (
                <>
                    <AdminBadge userId={user.id} />
                    <AccountMenu email={user.email ?? ""} />
                </>
            ) : (
                <button
                    type="button"
                    onClick={() => openSignIn()}
                    className="inline-flex min-h-11 items-center rounded-md border border-ink px-3.5 text-[15px] font-semibold text-ink hover:bg-paper-deep sm:min-h-9"
                >
                    Sign in
                </button>
            )}
        </div>
    );
}
