"use client";
import { COLLECTIONS, TAGLINE } from "@/lib/brand";

const STARTERS = [
    { question: "What is the significance of the Urim and Thummim?", source: "Prophetic instruments and the Restoration" },
    { question: "Explain the Word of Wisdom and its health principles", source: "Doctrine and Covenants 89" },
    { question: "What does Alma 32 teach about faith?", source: "Book of Mormon institute manual" },
    { question: "What happened at Liberty Jail?", source: "Church History Topics" },
];

interface Props {
    onSelect: (question: string) => void;
    disabled: boolean;
}

// The empty chat: what the app does, questions to start from, and what it searches.
export function WelcomeScreen({ onSelect, disabled }: Props) {
    return (
        <section className="mx-auto w-full max-w-[700px] px-5 pb-10 pt-8 sm:px-10 sm:pt-12">
            <h1 className="max-w-[15em] text-balance font-serif text-[clamp(32px,6vw,48px)] font-[650] leading-[1.08] tracking-[-0.015em] text-ink">
                {TAGLINE}
            </h1>
            <p className="mt-4 max-w-[34em] font-serif text-[18px] leading-relaxed text-ink-soft sm:text-[19px]">
                Ask a question. Each answer comes only from Church study sources, with a footnote at every statement
                pointing to the passage it came from.
            </p>

            <h2 className="mb-2.5 mt-9 font-serif text-[17px] italic text-ink-soft">Start with a question</h2>
            <ul className="grid gap-2.5 sm:grid-cols-2">
                {STARTERS.map(({ question, source }) => (
                    <li key={question}>
                        <button
                            type="button"
                            onClick={() => onSelect(question)}
                            disabled={disabled}
                            className="h-full w-full rounded-md border border-rule bg-leaf px-4 py-3 text-left hover:border-ink-soft hover:bg-paper-deep
                              disabled:cursor-not-allowed disabled:opacity-60"
                        >
                            <span className="block font-serif text-[17px] font-medium leading-snug text-ink">{question}</span>
                            <span className="mt-1 block font-serif text-sm italic text-ink-soft">{source}</span>
                        </button>
                    </li>
                ))}
            </ul>

            <h2 className="mb-1.5 mt-9 font-serif text-[17px] italic text-ink-soft">What it searches</h2>
            <ul>
                {COLLECTIONS.map(({ name, about }) => (
                    <li key={name} className="flex flex-wrap items-baseline gap-x-2 py-1.5 sm:flex-nowrap">
                        <span className="font-serif text-[17px] font-medium text-ink">{name}</span>
                        <span aria-hidden="true" className="hidden flex-1 -translate-y-1 border-b border-dotted border-rule sm:block" />
                        <span className="w-full text-sm text-ink-soft sm:w-auto sm:text-right">{about}</span>
                    </li>
                ))}
            </ul>
        </section>
    );
}
