import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { APP_NAME } from "@/lib/brand";
import { SiteFooter } from "./SiteFooter";

// The layout of the About and Privacy pages: a plain reading column.
export function InfoPage({ title, children }: { title: string; children: React.ReactNode }) {
    return (
        <div className="flex min-h-dvh flex-col">
            <header className="border-b border-rule px-5 py-3 sm:px-10">
                <div className="mx-auto flex max-w-[680px] items-center justify-between gap-4">
                    <Link href="/" className="font-serif text-[17px] font-[650] text-ink">
                        {APP_NAME}
                    </Link>
                    <Link href="/" className="inline-flex min-h-11 items-center gap-1.5 text-[15px] font-semibold text-blue">
                        <ArrowLeft size={16} aria-hidden="true" /> Back to the chat
                    </Link>
                </div>
            </header>
            <main className="mx-auto w-full max-w-[680px] flex-1 px-5 py-10 sm:px-10">
                <h1 className="font-serif text-[clamp(30px,5vw,40px)] font-[650] leading-tight text-ink">{title}</h1>
                <div
                    className="mt-6 font-serif text-[17.5px] leading-[1.7] text-ink
                      [&_a]:text-blue [&_a]:underline [&_a]:underline-offset-[3px] [&_h2]:mb-2 [&_h2]:mt-9 [&_h2]:text-[21px] [&_h2]:font-[650]
                      [&_li]:my-1.5 [&_p]:mb-4 [&_ul]:mb-4 [&_ul]:list-disc [&_ul]:pl-6"
                >
                    {children}
                </div>
            </main>
            <footer className="border-t border-rule px-5 py-3 sm:px-10">
                <SiteFooter className="mx-auto max-w-[680px]" />
            </footer>
        </div>
    );
}
