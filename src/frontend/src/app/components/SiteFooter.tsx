import Link from "next/link";
import { NOT_OFFICIAL, NOT_OFFICIAL_SHORT } from "@/lib/brand";

// "Not an official product…" (shortened on phones), with About and Privacy.
export function SiteFooter({ className = "" }: { className?: string }) {
    return (
        <div className={`flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[13px] text-ink-soft ${className}`}>
            <p>
                <span className="sm:hidden">{NOT_OFFICIAL_SHORT}</span>
                <span className="hidden sm:inline">{NOT_OFFICIAL}</span>
            </p>
            <nav aria-label="About this app" className="flex gap-1">
                <Link href="/about" className="inline-flex min-h-11 items-center px-1.5 underline underline-offset-[3px] hover:text-ink sm:min-h-0">
                    About
                </Link>
                <Link href="/privacy" className="inline-flex min-h-11 items-center px-1.5 underline underline-offset-[3px] hover:text-ink sm:min-h-0">
                    Privacy
                </Link>
            </nav>
        </div>
    );
}
