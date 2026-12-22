"use client";
import { useEffect, useState } from "react";
import { Check, Copy } from "lucide-react";

const COPIED_FOR_MS = 2000;

// Copies text to the clipboard and says "Copied" for a moment.
export function CopyButton({ text, disabled = false }: { text: string; disabled?: boolean }) {
    const [state, setState] = useState<"idle" | "copied" | "failed">("idle");

    useEffect(() => {
        if (state === "idle") return;
        const timer = setTimeout(() => setState("idle"), COPIED_FOR_MS);
        return () => clearTimeout(timer);
    }, [state]);

    const copy = async () => {
        try {
            await navigator.clipboard.writeText(text);
            setState("copied");
        } catch {
            // No clipboard access (e.g. an insecure context or a denied permission).
            setState("failed");
        }
    };

    return (
        <button
            type="button"
            onClick={copy}
            disabled={disabled}
            aria-label={state === "copied" ? "Answer copied" : "Copy answer"}
            className="inline-flex min-h-11 items-center gap-1.5 rounded-md px-2 text-sm text-ink-soft hover:bg-paper-deep hover:text-ink
              disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-9"
        >
            {state === "copied" ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
            <span aria-live="polite">{state === "copied" ? "Copied" : state === "failed" ? "Couldn't copy" : "Copy"}</span>
        </button>
    );
}
