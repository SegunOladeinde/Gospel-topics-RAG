"use client";
import { useEffect, useState } from "react";
import { Show, SignInButton, UserButton, useAuth } from "@clerk/nextjs";

// Asks the server whether the signed-in user is an admin (ADMIN_EMAILS is
// server-only). Display only: /api/query re-checks on every question.
function AdminBadge() {
    const { userId } = useAuth();
    // Remember which user the answer was for, so a stale answer never shows
    // after switching accounts.
    const [adminUserId, setAdminUserId] = useState<string | null>(null);

    useEffect(() => {
        if (!userId) return;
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

    if (!userId || adminUserId !== userId) return null;
    return (
        <span
            title="Admin: no daily question limit"
            className="whitespace-nowrap rounded border border-gilt px-2 py-0.5 text-[13px] font-semibold text-gilt-text"
        >
            Admin<span className="hidden sm:inline">, no limit</span>
        </span>
    );
}

// Sign in, or the account menu (and the admin badge) once signed in.
export function AuthControls() {
    return (
        <div className="flex items-center gap-2.5">
            <Show when="signed-out">
                <SignInButton mode="modal">
                    <button
                        type="button"
                        className="inline-flex min-h-11 items-center rounded-md border border-ink px-3.5 text-[15px] font-semibold text-ink hover:bg-paper-deep sm:min-h-9"
                    >
                        Sign in
                    </button>
                </SignInButton>
            </Show>
            <Show when="signed-in">
                <AdminBadge />
                <UserButton appearance={{ elements: { avatarBox: "h-8 w-8 rounded-full ring-1 ring-rule" } }} />
            </Show>
        </div>
    );
}
